# Task: "One second in RatCity" — a 15-s looping opening video for the RatCity talk

## Goal
Make a short, real-time video for the **opening slide** of my 17 Dec talk. It shows one
15-second stretch of the 2025-12-16 morning block (recording `20251216_094334`) in two parts:

- **Left:** the real arena footage, with every tracked rat marked.
- **Right:** four spike rasters, one per implanted rat (613, 615, 630, 631), for the same 15 s,
  with a sweeping time cursor.

It plays **at real time (1×)** and loops on the slide. The audience has just sat down, so it
must read in seconds: many rats, four brains recorded at once, everything on one clock.

I will put the big callout numbers ("12 rats", "4 brains", "N neurons", …) on the slide as
editable text, so **do not burn callouts into the video**. Instead, write every number I
need into `summary.json`, computed from the data.

This is real data only. No interpolated, smoothed-into-existence or invented spikes,
positions or events. Read `CLAUDE.md` first, especially:
- per-animal ephys windows ("The session's duration is not a thing");
- APT tracking formats, placeholder rows, `apt_tracklet_names`, `rat4635 → rat635`;
- the APT frame clock (`load_apt_frame_timestamps`; never index the raw 40 Hz `_ts.npy` by APT frame);
- the canonical event file (`HZ-DATA-007`, 1141 rows);
- `pixels_per_cm` (positions stay in pixels);
- "All animals in a session share one ephys clock".

## Work in plan mode first
Read these, then give me a short plan (files, functions, parameters, commands) and wait for my OK:

- `analysis/trajectory_exports/export_arena_video.py`: `prepare()` already does most of the
  data work for one focal rat. It loads quality units (`xc.quality_indices`), syncs events,
  finds APT chunks overlapping a window, resolves every rat's track onto the ephys clock
  (`resolve_tracking_on_ephys_clock`), maps ephys time to APT movie frames
  (`map_times_to_frames`), and extracts frames from `<video>/social_videos4APT/<movie>.avi`
  (`_extract_frames`). Reuse its helpers, themes (`light`), palettes and writer. **Do not
  modify that script**; if you need a helper made importable, tell me first.
- `ingestion/multi_animal_session.py` (`MultiAnimalSession`), `ingestion/data_paths.py`,
  `video/tracking_import.py`, `video/behavioral_events.py`, `gui/explore_cache.py`.
- `ingestion/feral_import.py` (`load_feral_events`), and
  `results/feral_import/feral_dyadic_events.csv` if it exists.

New script: `analysis/trajectory_exports/export_one_second_video.py`, with stages
`--stage scan|prepare|render|all`.

## Stage 1 — scan: propose windows, then STOP
1. Load the four implanted rats for `20251216_094334`. Use quality units only, and each rat's
   own measured window. rat615 records only about [377, 4029] s, so every candidate must lie
   inside **all four** quality windows.
2. Restrict to time covered by APT chunks whose frame clock is the real `_ts.npy`
   (`timestamp_source == "apt_ts_npy"`; this is true for the Dec-16 movies 0859–1129), so
   video frames match exactly.
3. Slide a 15-s window in 1-s steps and score each one by:
   - the number of scored events (canonical file) involving any implanted rat, double weight
     when two implanted rats interact with each other;
   - the number of rats tracked in ≥ 90 % of frames;
   - all four rats having spikes. Reject windows where any implanted rat has fewer than 30
     quality units firing.
4. Print the **top 5 non-overlapping candidates**. For each one, give:
   - the ephys start time and local wall-clock start (America/New_York);
   - the events in the window (type, initiator → victim);
   - the rats tracked;
   - units firing per implanted rat;
   - total spikes.
5. **Stop and wait for me to pick one** (or give `--t-start` directly).

## Stage 2 — prepare (window chosen)
Write `results/one_second/cache/one_second_<t0>.pkl`. The render stage must not touch the
share. The cache holds:

- **Frames:** APT movie frames for every output frame at 30 fps over the 15 s (450 frames),
  each matched to the nearest APT frame by the frame clock. Downscale to the render width.
  Record the max |Δt| between an output frame and its source frame; it must be ≤ 25 ms.
- **Tracks:** every rat's track over the window plus 3 s before it, from the APT keypoints
  (centre), with placeholder rows dropped. Do not fill gaps: a rat that is untracked in a
  frame is simply not drawn.
- **Spikes:** for each implanted rat, quality-unit spike times in the window. Order units by
  a rastermap (or 1-D) sort fitted on the 5 minutes around the window, for structure; record
  the method used.
- **Events:** scored events (canonical file, row count recorded) overlapping the window, and
  FERAL reciprocal events if available (`min_support='reciprocal'`), kept separate and
  labelled as automatic.

## Stage 3 — render
1920×1080, 30 fps, 15 s (450 frames), light theme matching the deck (white background,
Arial-like font, nothing under ~18 px).

- **Left, about 58 % of the width: arena footage.**
  - Every tracked rat gets a small neutral-grey ring with its ID.
  - The **four implanted rats** get larger rings in four distinct colours, plus a 2-s trail.
    Run the colours through the repo's palette checks / dataviz conventions so they stay
    distinguishable for colour-blind viewers. These colours are reused in the rasters.
  - A tiny headstage glyph or "●" badge marks the implanted rats, with a one-line legend:
    "● recorded brain".
  - When a scored event starts, draw a short line between the two rats for ~1 s, plus a
    small label with the event type spelled out ("chase", "fight", …).
- **Right, about 42 %: four stacked raster panels**, one per implanted rat, in the same
  colour as its ring.
  - Panel title: "rat631 · 149 neurons" (real counts).
  - Show the full 15 s for each panel. A vertical cursor sweeps left to right. Spikes before
    the cursor are drawn in the rat's colour at full opacity; after the cursor, light grey.
  - Each spike is a short vertical tick, one row per unit, with no smoothing.
  - When an event involves that rat, shade a light band at the event time on its panel.
  - One shared time axis at the bottom (0–15 s), plus a small "real time · 1×" tag.
- **Top-left: the wall clock** (HH:MM:SS.s, local time), updated every frame. This is the
  "one clock" message.
- **Seamless loop:** the loop is a hard cut back to t = 0. Make it unobtrusive: fade the
  cursor and trails in over the first 0.3 s and out over the last 0.3 s. Do not crossfade
  the footage.
- **Bottom footer:** one small, honest line, e.g. "2025-12-16 · real data, real time · APT
  tracking (pixels) · Kilosort 4 quality units · scored events". No other text.

Write `--preview 0,150,300,449` PNGs first and **show them to me before the full render**.
Then render, and transcode to H.264:

`-c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart`

to `results/one_second/one_second_ratcity_<t0>_h264.mp4`, plus a poster PNG at frame 225.

## summary.json (the slide callouts read from this; every value from the data)
- **Window:** ephys t0/t1, local wall-clock start/end, the movie(s) used, max frame |Δt|.
- **Rats:** in the arena that day (from `apt_tracklet_names`), tracked in the window (≥ 1
  frame and ≥ 90 % of frames), and the implanted IDs.
- **Neurons:** quality units per implanted rat and in total; spikes per rat and in total in
  the 15 s.
- **Video:** 40 Hz source rate and number of source frames in the window.
- **Ephys:** 30,000 samples/s per channel. Give the channel count per probe only if you can
  read it from the data; otherwise leave it null.
- **Events:** scored events in the window (by type) and FERAL reciprocal events in the window.
- **Provenance:** the event-file name and row count, the rastermap/sort method, and the
  script commit hash.

## Rules
- Do not modify `config/`, `.gui_cache/`, `export_arena_video.py`, the ingestion modules,
  or any decoder.
- A mock-data test, `tests/test_one_second_video.py`, should cover:
  - the window scoring;
  - the frame-matching tolerance;
  - "untracked rats are not drawn";
  - spikes landing in the right panel and time bin.

  Run `python -m pytest tests/ -q -m "not slow"`.
- Do not write to the lab notebook. Do not commit; I'll review the diff.

## Definition of done
- I picked the window from the stage-1 list.
- I saw the previews.
- The final MP4 is 1920×1080, 30 fps, exactly 15.0 s, H.264/yuv420p, and plays in PowerPoint.
- `summary.json` matches what is drawn.
- The tests pass.
- Final message: the commands to reproduce, the output paths, the key numbers from
  `summary.json`, and anything skipped or uncertain.
