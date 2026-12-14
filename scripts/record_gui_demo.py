"""Scripted screen recording of the Panel interactive GUI (gui/interactive_app.py).

Drives the app through a fixed shot list with Playwright and records it to an MP4,
so the demo video is reproducible: re-run after a GUI change and get the same cut.

Shot list
  About 35 s at the default pacing: ~15 s in the browser, ~20 s in Explore.
  1. Session browser: click the first three blocks with ephys and tracked video (one
     per day; the detail pane follows), filter to one date, pick the block + animal
  2. Explore session: timeline / rastermap / embedding / trajectory load
  3. Sweep the shared time cursor across the timeline and rastermap
  4. Zoom and pan the timeline (PCA + trajectory re-filter to the window)
  5. Hover the trajectory (moves the cursor back in the Bokeh plots), rotate the 3-D PCA
  6. Optional: drag "PCA smoothing" to --smooth seconds (the app default is 1 s)
  7. Optional embedding tabs (e.g. "CEBRA (position)")
  8. Switch the trajectory to the other tracking source (APT -> manual), hold

The browse clicks show per-animal tracking rows only for days whose tracking grid
is cached: run `python scripts/build_session_index.py --cohort cohort7 --timelines`
after tracking files change (the grids are keyed on the files' signatures).

Run it on the workstation (the app needs the //nearline share):

    panel serve gui/interactive_app.py --port 5006            # terminal 1
    python scripts/record_gui_demo.py --out gui_demo.mp4      # terminal 2

One clip per shot (for a slide each), cut from the same single run, since every
shot starts from the state the previous one left:

    python scripts/record_gui_demo.py --out gui_demo.mp4 --clips              # → gui_demo_clips/
    python scripts/record_gui_demo.py --out gui_demo.mp4 --clips --only cursor,zoom,hover

Run headed (the default). Headless Chromium draws WebGL in software, and every cursor
move redraws the 3-D Plotly scene, so the page lags and mouse motion gets jerky.

Requirements: pip install playwright imageio-ffmpeg ; python -m playwright install chromium
(imageio-ffmpeg only supplies an ffmpeg binary; an ffmpeg on PATH works too.)

Warm up first so the recording does not show loading messages: with the same
`panel serve` process, open the same block once in a normal browser tab and wait until
it is fully loaded (click "Fit CEBRA (position)" too if you want that tab; fitted
embeddings are cached). The server process keeps the loaded data, so the scripted
visit is an instant restore. Then close that tab and run this script.

Debugging selectors: --step pauses before each shot (headed); PWDEBUG=1 opens the
Playwright inspector.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.async_api import Page, async_playwright

# ─────────────────────────────────────────────────────────────────────────────
# In-page overlay: a visible cursor (recordings never show the OS pointer), a
# click pulse, and an optional caption bar. Injected before any page script runs.
# ─────────────────────────────────────────────────────────────────────────────
OVERLAY_JS = r"""
(() => {
  if (window.__demoOverlay) return;
  window.__demoOverlay = true;
  const install = () => {
    const css = document.createElement('style');
    css.textContent = `
      #__demo_cursor{position:fixed;left:-100px;top:-100px;width:22px;height:22px;
        margin:-11px 0 0 -11px;border-radius:50%;pointer-events:none;z-index:2147483647;
        background:rgba(255,200,0,.35);border:2px solid rgba(230,120,0,.95);
        box-shadow:0 0 0 1px rgba(255,255,255,.8);transition:transform .08s ease-out}
      #__demo_cursor.down{transform:scale(.7);background:rgba(255,120,0,.6)}
      .__demo_pulse{position:fixed;width:44px;height:44px;margin:-22px 0 0 -22px;
        border-radius:50%;border:3px solid rgba(230,120,0,.9);pointer-events:none;
        z-index:2147483646;animation:__demo_p .5s ease-out forwards}
      @keyframes __demo_p{from{transform:scale(.3);opacity:1}to{transform:scale(1.4);opacity:0}}
      #__demo_caption{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);
        max-width:80vw;padding:10px 22px;border-radius:8px;pointer-events:none;
        z-index:2147483645;background:rgba(20,24,32,.82);color:#fff;
        font:500 22px/1.35 "Segoe UI",Arial,sans-serif;opacity:0;transition:opacity .35s}
      #__demo_caption.on{opacity:1}`;
    document.head.appendChild(css);
    const cur = document.createElement('div'); cur.id = '__demo_cursor';
    const cap = document.createElement('div'); cap.id = '__demo_caption';
    document.body.append(cur, cap);
    const opt = {capture: true, passive: true};
    window.addEventListener('mousemove', e => {
      cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px';
    }, opt);
    window.addEventListener('mousedown', e => {
      cur.classList.add('down');
      const p = document.createElement('div'); p.className = '__demo_pulse';
      p.style.left = e.clientX + 'px'; p.style.top = e.clientY + 'px';
      document.body.appendChild(p); setTimeout(() => p.remove(), 600);
    }, opt);
    window.addEventListener('mouseup', () => cur.classList.remove('down'), opt);
    window.__demoCaption = (text) => {
      if (text) { cap.textContent = text; cap.classList.add('on'); }
      else cap.classList.remove('on');
    };
  };
  if (document.body) install(); else document.addEventListener('DOMContentLoaded', install);
})();
"""

# Bounding boxes of visible canvases, walking open shadow roots (Panel and Bokeh
# render everything inside them). Bokeh canvases sit inside a `.bk-Canvas`.
CANVASES_JS = r"""
() => {
  const out = [];
  const walk = (root) => {
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) walk(el.shadowRoot);
      if (el.tagName !== 'CANVAS') continue;
      const r = el.getBoundingClientRect();
      if (r.width < 50 || r.height < 50) continue;
      const vis = getComputedStyle(el).visibility !== 'hidden';
      if (!vis) continue;
      // Bokeh 3 puts its canvases in the shadow root of a `.bk-Canvas` host.
      const host = el.getRootNode().host;
      const bokeh = el.classList.contains('bk-layer') || !!el.closest('.bk-Canvas') ||
                    !!(host && host.classList && host.classList.contains('bk-Canvas'));
      out.push({x: r.x, y: r.y, w: r.width, h: r.height, bokeh});
    }
  };
  walk(document);
  return out;
}
"""


# Clear the row selection of every Panel Tabulator in the page. In BokehJS the
# model (panel.models.tabulator.DataTabulator) has no `selection` property: the
# Python widget's `selection` is synced through `source.selected.indices`.
# Returns how many tables had a selection.
CLEAR_TABULATOR_SELECTION_JS = r"""
() => {
  let n = 0;
  for (const doc of (window.Bokeh && window.Bokeh.documents) || []) {
    const models = doc._all_models ? doc._all_models.values() : (doc.all_models || []);
    for (const m of models) {
      if (!String(m.type || '').endsWith('DataTabulator')) continue;
      const sel = m.source && m.source.selected;
      if (sel && sel.indices && sel.indices.length) { sel.indices = []; n++; }
    }
  }
  return n;
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Recorders
# ─────────────────────────────────────────────────────────────────────────────
def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class Screencast:
    """Full-quality capture via the Chrome DevTools screencast.

    Playwright's built-in video is VP8 at ~1 Mbit/s, which smears small text at
    1080p. Here every composited frame is saved as a JPEG with its timestamp,
    then encoded to H.264 at a constant frame rate. Frames arrive only when the
    page repaints, so idle stretches cost nothing.
    """

    def __init__(self, page: Page, frames_dir: Path, width: int, height: int, quality: int):
        self.page, self.dir = page, frames_dir
        self.width, self.height, self.quality = width, height, quality
        self.frames: list[tuple[float, Path]] = []
        self.t_end: float | None = None
        self.cdp = None

    async def start(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cdp = await self.page.context.new_cdp_session(self.page)
        self.cdp.on("Page.screencastFrame", self._on_frame)
        await self.cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": self.quality,
            "maxWidth": self.width, "maxHeight": self.height, "everyNthFrame": 1})

    def _on_frame(self, params):
        ts = params.get("metadata", {}).get("timestamp") or time.time()
        path = self.dir / f"{len(self.frames):06d}.jpg"
        path.write_bytes(base64.b64decode(params["data"]))
        self.frames.append((float(ts), path))
        ack = asyncio.ensure_future(
            self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))
        # An ack still in flight when the browser closes fails with
        # TargetClosedError; collect it so it is not printed as a stray traceback.
        ack.add_done_callback(lambda f: f.cancelled() or f.exception())

    async def stop(self):
        await self.cdp.send("Page.stopScreencast")
        self.t_end = time.time()

    def encode(self, out: Path, fps: int, ffmpeg: str, trim_start: float = 0.0):
        if not self.frames:
            raise RuntimeError("no frames captured")
        lst = self.dir / "frames.txt"
        lines = []
        for i, (ts, path) in enumerate(self.frames):
            nxt = self.frames[i + 1][0] if i + 1 < len(self.frames) else max(self.t_end, ts + 0.5)
            # True gaps, never rounded up to 1/fps: frames often arrive faster
            # than that, and rounding stretched the video past real time (which
            # also misplaced --clips cuts). The fps filter resamples afterwards.
            dur = max(nxt - ts, 1e-3)
            lines += [f"file '{path.resolve().as_posix()}'", f"duration {dur:.4f}"]
        lines.append(f"file '{self.frames[-1][1].resolve().as_posix()}'")
        lst.write_text("\n".join(lines) + "\n")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst)]
        if trim_start > 0:
            cmd += ["-ss", f"{trim_start:.2f}"]
        cmd += ["-vf", f"fps={fps},scale={self.width}:{self.height}:flags=lanczos,format=yuv420p",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-movflags", "+faststart", str(out)]
        subprocess.run(cmd, check=True)


# ─────────────────────────────────────────────────────────────────────────────
# The demo
# ─────────────────────────────────────────────────────────────────────────────
class Demo:
    def __init__(self, page: Page, args):
        self.page, self.a = page, args
        # (shot name, wall-clock start) for --clips; same clock as the screencast
        # frame timestamps (seconds since the epoch).
        self.marks: list[tuple[str, float]] = []

    # pacing ---------------------------------------------------------------
    async def hold(self, seconds: float):
        await self.page.wait_for_timeout(int(seconds * 1000 * self.a.speed))

    async def caption(self, text: str | None):
        if self.a.captions:
            await self.page.evaluate("t => window.__demoCaption && window.__demoCaption(t)", text)

    async def shot(self, name: str, caption: str | None = None):
        print(f"  ▶ {name}", flush=True)
        if self.a.step:
            await asyncio.get_running_loop().run_in_executor(
                None, input, f"    [step] Enter to run '{name}'… ")
        self.marks.append((name, time.time()))
        await self.caption(caption)

    # mouse ----------------------------------------------------------------
    async def glide(self, x1, y1, x2, y2, seconds: float, fps: int = 50):
        """Move the mouse in a straight line, taking `seconds` of wall time.

        Paced by the clock, not a step count: each mouse.move waits until the page
        has handled the event, and a busy page (every cursor move redraws the 3-D
        Plotly scene) would otherwise stretch a 7 s sweep to minutes. A slow page
        gets fewer, larger steps instead.
        """
        dur = max(seconds * self.a.speed, 1e-3)
        t0, n = time.monotonic(), 0
        while True:
            f = min((time.monotonic() - t0) / dur, 1.0)
            await self.page.mouse.move(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f)
            n += 1
            if f >= 1.0:
                break
            await self.page.wait_for_timeout(1000 // fps)
        if dur >= 1.0 and n < dur * fps / 4:
            print(f"    (page lagging: {n} mouse moves in {dur:.1f} s; motion will be jerky)")
        self._pos = (x2, y2)

    async def glide_to(self, x, y, seconds: float = 0.6):
        x0, y0 = getattr(self, "_pos", (x, y))
        await self.glide(x0, y0, x, y, seconds)

    async def click_locator(self, loc, pause: float = 0.4, glide: float = 0.6):
        await loc.scroll_into_view_if_needed()
        box = await loc.bounding_box()
        await self.glide_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, glide)
        await self.hold(pause)
        await loc.click()

    async def drag(self, x1, y1, x2, y2, seconds: float):
        await self.glide_to(x1, y1)
        await self.page.mouse.down()
        await self.glide(x1, y1, x2, y2, seconds)
        await self.page.mouse.up()

    async def wheel(self, x, y, ticks: int, dy: float = -120, gap: float = 0.18):
        await self.glide_to(x, y)
        for _ in range(ticks):
            await self.page.mouse.wheel(0, dy)
            await self.hold(gap)

    async def scroll_to(self, locator, block: str = "end", seconds: float = 1.2):
        """Smooth-scroll the page (the bottom row is below the fold at 900 px)."""
        await locator.evaluate(f"el => el.scrollIntoView({{behavior: 'smooth', block: '{block}'}})")
        await self.hold(seconds)

    # page geometry --------------------------------------------------------
    async def bokeh_plots(self, min_width: float = 400):
        """Visible Bokeh plot canvases, top to bottom, one per plot."""
        boxes = [c for c in await self.page.evaluate(CANVASES_JS)
                 if c["bokeh"] and c["w"] >= min_width]
        out = []
        for b in sorted(boxes, key=lambda c: (c["y"], c["x"])):
            if not any(abs(b["y"] - o["y"]) < 4 and abs(b["x"] - o["x"]) < 4 for o in out):
                out.append(b)
        return out

    @staticmethod
    def frame_of(box, left=75, right=25, top=35, bottom=45):
        """Approximate plot area inside a Bokeh canvas (axes and title excluded)."""
        return (box["x"] + left, box["y"] + top,
                box["x"] + box["w"] - right, box["y"] + box["h"] - bottom)

    async def plotly_boxes(self):
        locs = self.page.locator(".js-plotly-plot")
        boxes = []
        for i in range(await locs.count()):
            b = await locs.nth(i).bounding_box()
            if b and b["width"] > 200 and b["height"] > 200:
                boxes.append(b)
        return sorted(boxes, key=lambda b: b["x"])

    # setup (before capture) ---------------------------------------------------
    async def reset(self):
        """Bring a warm server to a clean session browser; runs before capture.

        The app restores its last view on reload (`habitat_last_state` in
        pn.state.cache, there so theme toggles keep your place), so after a
        warm-up it opens straight into Explore with the last row preselected.
        """
        page, timeout = self.page, self.a.load_timeout * 1000
        rows = page.locator(".tabulator-row")
        back = page.get_by_role("button", name=re.compile("Session browser"))
        await rows.first.or_(back).first.wait_for(timeout=timeout)
        if await back.is_visible() and not await rows.first.is_visible():
            print("  (app restored the Explore view; going back to the browser)")
            # The button lives in the template sidebar, which is collapsed here,
            # so the main card covers it and a real click never lands. Off
            # camera, so fire the click event on the button directly.
            await back.dispatch_event("click")
            await rows.first.wait_for(timeout=timeout)
            # After that swap the browser layout no longer stretches to the
            # window (content stops ~610 px down, day timeline cut off). The app
            # now remembers view="browser", so a reload lays it out cleanly.
            await page.reload(wait_until="domcontentloaded")
            await rows.first.wait_for(timeout=timeout)
        # Tabulator toggles on click, so a preselected row would be *deselected*
        # by the "select block" shot. Clear it, and start the table at the top.
        # Done on the Bokeh model, not by a click: just after the view swap the
        # layout is still moving and a row click gets intercepted. The model
        # change syncs to Python like a user deselect.
        n = await page.evaluate(CLEAR_TABULATOR_SELECTION_JS)
        if n:
            print(f"  (cleared a restored row selection in {n} table(s))")
            await page.wait_for_timeout(800)
        await page.locator(".tabulator-tableholder").first.evaluate("el => el.scrollTop = 0")
        await page.mouse.move(self.a.width * 0.5, self.a.height * 0.6)
        await page.wait_for_timeout(1500)       # let the detail pane settle

    # shots ----------------------------------------------------------------
    # Timings are budgeted for a ~35 s cut (--speed scales them all): about 15 s
    # in the session browser, then about 20 s in Explore.
    async def browser(self):
        a, page = self.a, self.page
        await self.shot("session browser",
                        "Session browser: one row per recording block, "
                        "from the capability manifest and a scan of the share")
        await page.locator(".tabulator-row").first.wait_for(timeout=a.load_timeout * 1000)
        self._pos = (a.width * 0.5, a.height * 0.6)
        await self.hold(0.8)

        await self.browse_blocks()

        if a.date:
            await self.shot("filter by date")
            flt = page.locator('.tabulator-col[tabulator-field="date"] input').first
            await self.click_locator(flt, pause=0.15, glide=0.45)
            await flt.fill("")
            await flt.press_sequentially(a.date, delay=50)
            await self.hold(0.5)

        await self.shot("select block", f"Pick a recording block: {a.date} {a.start}")
        row = page.locator(".tabulator-row")
        if a.start:
            row = row.filter(has=page.locator(
                '.tabulator-cell[tabulator-field="start"]', has_text=a.start))
        if "tabulator-selected" in (await row.first.get_attribute("class") or ""):
            await row.first.scroll_into_view_if_needed()   # a click would deselect it
            box = await row.first.bounding_box()
            await self.glide_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, 0.45)
        else:
            await self.click_locator(row.first, pause=0.15, glide=0.45)
        await self.hold(1.0)

        if a.animal:
            sel = page.locator("select").filter(
                has=page.locator("option", has_text=a.animal)).first
            if await sel.count():
                opts = await sel.locator("option").all_inner_texts()
                label = next((o for o in opts if a.animal in o), None)
                if label:
                    await self.click_locator(sel, pause=0.15, glide=0.45)
                    await sel.select_option(label=label)
                    await self.hold(0.4)

    async def browse_blocks(self):
        """Click the first few blocks from the top of the table that have both ephys
        and tracked video, one per day, so each detail pane shows tracking rows."""
        n, page = self.a.browse, self.page
        if n <= 0:
            return
        await self.shot("browse blocks", "Click any block: its day timeline, cells, "
                        "tracking and events appear on the right")

        def nonzero(field):
            return page.locator(f'.tabulator-cell[tabulator-field="{field}"]',
                                has_text=re.compile(r"^\s*[1-9]"))
        rows = (page.locator(".tabulator-row")
                .filter(has=nonzero("ephys_animals")).filter(has=nonzero("tracked")))
        target = self.a.date.replace("-", "")
        picked, dates = [], set()
        for i in range(await rows.count()):
            row = rows.nth(i)
            if not await row.is_visible():
                continue
            date = (await row.locator('.tabulator-cell[tabulator-field="date"]')
                    .inner_text()).strip()
            # Skip the demo's own day, so picking it later still changes the pane.
            if date in dates or date.replace("-", "") == target:
                continue
            picked.append(row)
            dates.add(date)
            if len(picked) == n:
                break
        for row in picked:
            await self.click_locator(row, pause=0.15, glide=0.45)
            await self.hold(1.7)

    async def explore(self):
        a, page = self.a, self.page
        await self.shot("explore", "Explore: timeline, rastermap, population embedding "
                        "and trajectory, linked by one time cursor")
        await self.click_locator(page.get_by_role("button", name=re.compile("Explore session")),
                                 pause=0.15, glide=0.45)
        # Loaded = two wide Bokeh plots (timeline + rastermap) and the Plotly panes.
        deadline = time.monotonic() + a.load_timeout
        while time.monotonic() < deadline:
            if len(await self.bokeh_plots(min_width=a.width * 0.4)) >= 2 \
                    and len(await self.plotly_boxes()) >= 2:
                break
            await page.wait_for_timeout(200)
        else:
            raise TimeoutError(
                f"explore view did not finish loading in {a.load_timeout:.0f} s "
                f"(Bokeh plots: {len(await self.bokeh_plots(min_width=a.width * 0.4))}/2, "
                f"Plotly panes: {len(await self.plotly_boxes())}/2); warm the cache first")
        # A disk-cache hit draws at once, then loads the full spike data in a worker
        # thread under a blue "…in the background" alert; wait for it to clear so the
        # layout does not jump mid-shot. (A warm server process skips all of this.)
        busy = page.get_by_text(re.compile(r"in the background|Loading tracking"))
        while time.monotonic() < deadline:
            n = await busy.count()
            if n == 0 or not any([await busy.nth(i).is_visible() for i in range(n)]):
                break
            await page.wait_for_timeout(300)
        await self.hold(a.settle)

    async def cursor_sweep(self):
        await self.shot("cursor sweep", "One cursor: moving over the timeline moves it "
                        "in the rastermap, the PCA trajectory and the rat's position")
        timeline, raster = (await self.bokeh_plots(min_width=self.a.width * 0.4))[:2]
        x0, y0, x1, y1 = self.frame_of(timeline)
        ym = (y0 + y1) / 2
        await self.glide_to(x0 + 20, ym, 0.3)
        await self.glide(x0 + 20, ym, x1 - 20, ym, 2.6)
        rx0, ry0, rx1, ry1 = self.frame_of(raster)
        await self.glide(x1 - 20, ym, (rx0 + rx1) / 2, (ry0 + ry1) / 2, 0.6)
        await self.glide((rx0 + rx1) / 2, (ry0 + ry1) / 2, rx0 + 40, (ry0 + ry1) / 2, 0.9)

    async def zoom_pan(self):
        await self.shot("zoom + pan", "Zoom or pan the timeline: PCA and trajectory "
                        "re-filter to the visible window")
        timeline = (await self.bokeh_plots(min_width=self.a.width * 0.4))[0]
        x0, y0, x1, y1 = self.frame_of(timeline)
        ym = (y0 + y1) / 2
        self._pos = getattr(self, "_pos", (x0, ym))
        await self.glide_to(x0 + (x1 - x0) * self.a.zoom_at, ym, 0.3)
        await self.wheel(x0 + (x1 - x0) * self.a.zoom_at, ym, self.a.zoom_ticks, gap=0.08)
        await self.hold(0.7)
        xm = (x0 + x1) / 2
        await self.drag(xm + 120, ym, xm - 120, ym, 0.8)
        await self.hold(0.5)

    async def plotly_interactions(self):
        if await self.page.locator(".js-plotly-plot").count():
            await self.scroll_to(self.page.locator(".js-plotly-plot").last, seconds=0.8)
        boxes = await self.plotly_boxes()
        if len(boxes) < 2:
            return
        embed, traj = boxes[0], boxes[-1]
        await self.shot("hover trajectory", "Hover the trajectory: the cursor jumps "
                        "to that moment in the timeline and rastermap")
        tx, ty, tw, th = traj["x"], traj["y"], traj["width"], traj["height"]
        await self.glide_to(tx + tw * 0.3, ty + th * 0.35, 0.4)
        await self.glide(tx + tw * 0.3, ty + th * 0.35, tx + tw * 0.7, ty + th * 0.7, 1.8)

        await self.shot("rotate PCA", "3-D PCA of the population (rates smoothed, "
                        "σ = 1 s), coloured by time")
        ex, ey, ew, eh = embed["x"], embed["y"], embed["width"], embed["height"]
        await self.glide_to(ex + ew * 0.4, ey + eh * 0.55, 0.4)
        await self.drag(ex + ew * 0.4, ey + eh * 0.55, ex + ew * 0.65, ey + eh * 0.5, 1.1)
        await self.hold(0.4)

    def _smooth_slider(self):
        group = self.page.locator(".bk-input-group").filter(has_text="PCA smoothing")
        return group.first.locator(".noUi-handle"), group.first.locator(".noUi-base")

    async def pca_smoothing(self):
        """Optional (--smooth): drag the sidebar's PCA smoothing slider to another
        value; the trajectory refits on release. The server keeps the new value for
        later sessions, so set it back by hand afterwards if that matters."""
        s, page = self.a.smooth, self.page
        if s <= 0:
            return
        handle, track = self._smooth_slider()
        if not await handle.count():
            print("    (no PCA smoothing slider; skipped)")
            return
        now = float(await handle.get_attribute("aria-valuenow") or 0)
        if abs(now - s) < 1e-9:
            print(f"    (smoothing is already {s:g} s; shot skipped)")
            return
        await self.shot("PCA smoothing", f"Smooth the rates before the PCA (σ = {s:g} s): "
                        "the trajectory is refitted on the smoothed activity")
        lo = float(await handle.get_attribute("aria-valuemin") or 0)
        hi = float(await handle.get_attribute("aria-valuemax") or 5)
        await handle.scroll_into_view_if_needed()
        hb, tb = await handle.bounding_box(), await track.bounding_box()
        y = hb["y"] + hb["height"] / 2
        x_to = tb["x"] + tb["width"] * (s - lo) / (hi - lo)
        await self.drag(hb["x"] + hb["width"] / 2, y, x_to, y, 1.5)
        # A focused or hovered handle keeps its value tooltip on top of the
        # slider's label: blur it and move the mouse off to blank sidebar space.
        await handle.evaluate("el => el.blur()")
        await self.glide_to(tb["x"] + tb["width"] * 0.6, y + 45, 0.5)
        try:   # the refitted figure states its smoothing in the subtitle
            await page.get_by_text(re.compile(rf"σ = {s:g} s")).first.wait_for(timeout=60000)
        except Exception:
            print("    (the refitted PCA did not appear within 60 s)")
        await self.hold(2.5)

    async def embed_tabs(self):
        for name in self.a.tabs:
            await self.shot(f"tab {name}", f"Same window, another embedding: {name}")
            tab = self.page.locator(".bk-tab").filter(
                has_text=re.compile(rf"^\s*{re.escape(name)}\s*$"))
            if not await tab.count():
                print(f"    (no tab named {name!r}; skipped)")
                continue
            await self.click_locator(tab.first)
            await self.hold(2.0)
        if self.a.tabs:
            first = self.page.locator(".bk-tab").first
            await self.click_locator(first)
            await self.hold(1.0)

    async def traj_source(self):
        page = self.page
        btns = page.locator(".bk-btn-group button").filter(has_text=re.compile("tracking"))
        if await btns.count() < 2:
            print("    (block has one tracking source; toggle skipped)")
            return
        await self.shot("tracking source", "Manual vs APT tracking: different pixel "
                        "spaces, so they are switched, never mixed")
        # Switch to the source that is not showing (clicking the active button
        # changes nothing on screen). It stays there: the server remembers it per
        # browser session only, so the next take starts from the default again.
        classes = [await btns.nth(i).get_attribute("class") or "" for i in range(await btns.count())]
        active = next((i for i, c in enumerate(classes) if "bk-active" in c), 0)
        other = 1 if active == 0 else 0
        await self.click_locator(btns.nth(other), pause=0.1, glide=0.45)
        await self.hold(1.3)

    async def run(self):
        await self.browser()
        await self.explore()
        await self.cursor_sweep()
        await self.zoom_pan()
        await self.plotly_interactions()
        await self.pca_smoothing()
        await self.embed_tabs()
        await self.traj_source()
        await self.caption(None)
        await self.hold(self.a.final_hold)


# ─────────────────────────────────────────────────────────────────────────────
def cut_clips(video: Path, marks, origin: float, duration: float, out_dir: Path,
              ffmpeg: str, only: list[str], min_len: float = 0.5) -> list[Path]:
    """Cut ``video`` into one MP4 per shot.

    Shot i runs from its own start to the next shot's start (the last one to the
    end of the video). ``origin`` is the wall-clock time of video t=0. Shots are
    cut from the finished recording rather than recorded alone because each shot
    starts from the state the previous one left. Re-encoded, so cuts are
    frame-accurate rather than snapped to keyframes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (name, t) in enumerate(marks):
        start = max(t - origin, 0.0)
        end = marks[i + 1][1] - origin if i + 1 < len(marks) else duration
        end = min(end, duration)
        if end - start < min_len:        # e.g. a tab that turned out not to exist
            continue
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        dst = out_dir / f"{i + 1:02d}_{slug}.mp4"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{start:.3f}",
                        "-i", str(video), "-t", f"{end - start:.3f}",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                       check=True)
        print(f"  clip {dst.name}  ({end - start:4.1f} s)")
        written.append(dst)
    return written


async def main(a):
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    recorder = a.recorder
    if recorder == "screencast" and not ffmpeg:
        print("No ffmpeg found (pip install imageio-ffmpeg); using Playwright's built-in video.")
        recorder = "playwright"
    if a.clips and not ffmpeg:
        raise SystemExit("--clips needs ffmpeg (pip install imageio-ffmpeg)")

    work = Path(tempfile.mkdtemp(prefix="gui_demo_"))
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=a.headless)
        ctx_kw = dict(viewport={"width": a.width, "height": a.height},
                      device_scale_factor=a.scale)
        if recorder == "playwright":
            ctx_kw.update(record_video_dir=str(work),
                          record_video_size={"width": int(a.width * a.scale),
                                             "height": int(a.height * a.scale)})
        if a.dark:
            ctx_kw["color_scheme"] = "dark"
        ctx = await browser.new_context(**ctx_kw)
        t_ctx = time.time()        # ≈ t=0 of Playwright's own video
        await ctx.add_init_script(OVERLAY_JS)
        page = await ctx.new_page()
        page.set_default_timeout(a.load_timeout * 1000)

        url = a.url + (("&" if "?" in a.url else "?") + "theme=dark" if a.dark else "")
        demo = Demo(page, a)
        # Page load and the reset happen off camera: the screencast starts after
        # them, and Playwright's own video (which runs from context creation)
        # gets that stretch trimmed.
        await page.goto(url, wait_until="domcontentloaded")
        await demo.reset()
        cast = None
        if recorder == "screencast":
            cast = Screencast(page, work / "frames", int(a.width * a.scale),
                              int(a.height * a.scale), a.jpeg_quality)
            await cast.start()
        else:
            a.trim_start += time.time() - t_ctx

        t0 = time.monotonic()
        print(f"Recording {url} → {out}")
        failed = None
        try:
            await demo.run()
        except Exception as e:     # keep whatever was recorded
            failed = e
            print(f"!! stopped early: {e!r}", file=sys.stderr)
            await page.screenshot(path=str(out.with_suffix(".error.png")))
        print(f"  shots took {time.monotonic() - t0:.0f} s")

        if cast:
            await cast.stop()
        video = page.video
        await ctx.close()
        await browser.close()

    t_stop = time.time()
    if cast:
        print(f"Encoding {len(cast.frames)} frames …")
        cast.encode(out, a.fps, ffmpeg, a.trim_start)
        origin = cast.frames[0][0] + a.trim_start
        duration = cast.t_end - origin
    else:
        origin, duration = t_ctx + a.trim_start, t_stop - t_ctx - a.trim_start
        src = Path(await video.path())
        if out.suffix.lower() == ".webm" or not ffmpeg:
            dst = out if out.suffix.lower() == ".webm" else out.with_suffix(".webm")
            shutil.move(str(src), dst)
            out = dst
        else:
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{a.trim_start:.2f}",
                            "-i", str(src), "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                           check=True)
    if a.clips is not None and demo.marks:
        clip_dir = Path(a.clips).resolve() if a.clips else out.with_name(out.stem + "_clips")
        print(f"Cutting {len(demo.marks)} shots into {clip_dir} …")
        cut_clips(out, demo.marks, origin, duration, clip_dir, ffmpeg, a.only)
    if a.keep_frames:
        print(f"Frames kept in {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Done: {out}")
    if failed:
        raise SystemExit(1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:5006/interactive_app")
    ap.add_argument("--out", default="gui_demo.mp4")
    ap.add_argument("--date", default="2025-12-16", help="text typed into the Date filter")
    ap.add_argument("--start", default="09:43", help="Start column of the block to open")
    ap.add_argument("--animal", default="631", help="animal picked before Explore ('' = default)")
    ap.add_argument("--tabs", default="", help='comma-separated embedding tabs to show, '
                    'e.g. "CEBRA (position),UMAP" (fit them in the warm-up first)')
    ap.add_argument("--browse", type=int, default=3,
                    help="blocks to click first: the top ones with ephys and tracked video, "
                         "one per day, not the demo's own day (0 = skip)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="drag the PCA smoothing slider to this sigma (s) in an extra shot; "
                         "0 = no such shot (the app's default is already 1 s)")
    ap.add_argument("--zoom-ticks", type=int, default=3)
    ap.add_argument("--zoom-at", type=float, default=0.35,
                    help="where to zoom, as a fraction of the timeline width")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="multiplies every pause and mouse glide (>1 = slower)")
    ap.add_argument("--settle", type=float, default=0.5, help="pause after Explore loads (s)")
    ap.add_argument("--final-hold", type=float, default=1.0)
    ap.add_argument("--trim-start", type=float, default=0.0,
                    help="cut this many seconds off the start (page load and reset are already off camera)")
    ap.add_argument("--captions", action="store_true", help="burn in a caption per shot")
    ap.add_argument("--dark", action="store_true", help="Panel dark theme")
    ap.add_argument("--width", type=int, default=1920, help="viewport width (CSS px)")
    ap.add_argument("--height", type=int, default=1080, help="viewport height (CSS px)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="device scale factor; the video is viewport × scale. Keep the "
                         "viewport at 1920×1080 CSS px: at 1600×900 the fixed-width detail "
                         "pane and Explore sidebar overflow, the page scrolls sideways and "
                         "plots are clipped. --scale 2 gives a 4K file with the same layout")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--recorder", choices=["screencast", "playwright"], default="screencast")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--step", action="store_true", help="pause before each shot (debug)")
    ap.add_argument("--load-timeout", type=float, default=240.0)
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--clips", nargs="?", const="", default=None, metavar="DIR",
                    help="also write one MP4 per shot (default DIR: <out>_clips/), "
                         "e.g. one clip per slide")
    ap.add_argument("--only", default="",
                    help='with --clips: keep only shots whose name contains one of these '
                         'comma-separated strings, e.g. "cursor,zoom,hover"')
    a = ap.parse_args(argv)
    a.tabs = [t.strip() for t in a.tabs.split(",") if t.strip()]
    a.only = [t.strip() for t in a.only.split(",") if t.strip()]
    return a


if __name__ == "__main__":
    # Help text and progress lines use → / ▶, which a cp1252 pipe (output
    # redirected to a file on Windows) cannot encode.
    for _s in (sys.stdout, sys.stderr):
        _s.reconfigure(errors="replace")
    asyncio.run(main(parse_args()))
