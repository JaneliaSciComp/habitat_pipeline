"""REPORT.md + figures -> REPORT.pdf (markdown -> HTML -> headless Edge).

Run after the plot modules: ``python -m analysis.cell_type_network.make_report_pdf``
(Parts 1-2, ``REPORT.pdf``) and ``... make_report_pdf --part3`` (``manifolds/REPORT.pdf``).
"""
import re
import subprocess
import sys
from pathlib import Path

import markdown

from analysis._paths import results_dir

OUT = results_dir("cell_type_network")
SCRATCH = OUT / "cache"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# figures go at the end of the section whose heading starts with the key
FIGS = {
    "### 1. FS/RS classification": [("fig_classification",
        "Figure 1. Trough-to-peak width per cohort, with the data-driven cut (solid), guard band (grey) "
        "and the 0.4 ms reference (dotted); median templates by class; width against firing rate.")],
    "### 2B-i.": [("fig_ccg_examples",
        "Figure 2. The typical (median |z|) significant edge in each rat on the merge day: RS&rarr;FS "
        "excitation (top) and FS&rarr;RS inhibition (bottom). Grey bars: CCG; black: hollowed-Gaussian "
        "predictor; shading: the +1..4 ms test window.")],
    "### 2B-ii.": [("fig_sign_lags",
        "Figure 3. Output-sign status of RS and FS units per rat (2/3 rule, &ge;3 edges), and the lag of "
        "the CCG extremum for excitatory and inhibitory edges by presynaptic type.")],
    "### 2D-ii, iii.": [("fig_enrichment",
        "Figure 4. Motif enrichment per rat, log2(observed / null mean), main variant, all recordings. "
        "Grey bar: null 95% (&plusmn;1.96 sd); filled marker: q_family &lt; .05; black: pooled over rats; "
        "right margin: observed count.")],
    "### 2D-i.": [("fig_distance_waveform",
        "Figure 5a. Connection probability per testable pair vs distance, waveform tier; grey band: null 95%; "
        "thin lines: single rats."),
                  ("fig_distance_confirmed", "Figure 5b. As 5a, confirmed tier."),
                  ("fig_distance_reciprocal",
        "Figure 5c. Reciprocally connected pairs per testable unordered pair vs distance, both tiers, "
        "main variant; grey band: null 95% (main null, same 5,000 graphs as the enrichment tests); dashed: "
        "null mean; filled marker: observed outside the band (pointwise, uncorrected)."),
                  ("fig_distance_reciprocal_nosplit",
        "Figure 5d. As 5c with split-unit pairs excluded (nosplit variant).")],
    "### 2D-iv.": [("fig_chronic_waveform",
        "Figure 6a. Per-recording enrichment across the chronic recordings, waveform tier. Filled: p &lt; .05 "
        "per recording; grey bar: null 95%; triangle: drift-flagged recording."),
                   ("fig_chronic_confirmed", "Figure 6b. As 6a, confirmed tier.")],
    "### Strict variant": [("fig_enrichment_strict",
        "Figure 7. As Figure 4, strict edge set (p_asym &lt; .01). Not in family 22: filled markers are "
        "uncorrected p &lt; .05.")],
}

FIGS_P3 = {
    "### 3B.": [("fig_p3_rs_fs",
        "Figure 1. Left: mean standardised event-locked change of RS (blue) and FS (orange) units, "
        "movement-regressed, waveform tier. Middle and right: the rate-stratified RS&minus;FS contrast "
        "(circle: movement-regressed, the declared test; diamond: raw rates) against the circular-shift "
        "null 95% (grey); filled: q_family &lt; .05; right margin: RS/FS units entering the contrast."),
                ("fig_p3_timecourse",
        "Figure 2. Event-locked population rate of RS and FS units (sqrt counts, z-scored, smoothed "
        "0.2 s, baseline [&minus;2,&minus;1) s subtracted; mean &plusmn; s.e.m. over units; raw rates). "
        "Shading: baseline and response windows.")],
    "### Network test": [("fig_p3_network",
        "Figure 3. Connected (strict, split-excluded FS&rarr;RS inhibitory edge) minus matched "
        "unconnected FS&rarr;RS pairs in the across-event correlation of the two units' changes; "
        "strata within each FS unit by distance and target rate. Grey: label-permutation null 95%.")],
    "### 3A.": [("fig_p3_subspace",
        "Figure 4. Left: blocked-CV R&sup2; of population decoders against the circular-shift null "
        "(grey, up to its 95th percentile). Right: mean unit loading (r with the variable) of RS and "
        "FS units. Descriptive."),
                ("fig_p3_angles",
        "Figure 5. Smallest principal angle between subspaces (event: top 3 PCs of the event-locked "
        "mean; decoder: 1-D weight vector); grey: random subspace pairs above their 5th percentile.")],
    "### Family 25.": [("fig_p3x_compare",
        "Figure 6. RS&minus;FS contrast per rat and event family under family 23 ([0,1) s, movement-regressed; "
        "diamond: its raw-rate sensitivity), family 24 (centred window [&minus;0.5,0.5) s) and family 25 "
        "(IMU-matched controls, raw rates). Grey: each test's own null 95%; filled: q_family &lt; .05 within "
        "its own family; faded: not declared."),
                       ("fig_p3x_components",
        "Figure 7. The mean RS (blue) and FS (orange) change behind each contrast of Figure 6, waveform tier; "
        "filled: that component's own uncorrected p &lt; .05 (descriptive).")],
    "### Family 26.": [("fig_p3x_feral",
        "Figure 8. Family 26, FERAL multi-day: pooled RS&minus;FS contrast per rat and family (line; solid if "
        "q_family &lt; .05) with the pooled null 95% (grey), and the contrast of each single recording "
        "(open circles; MMDD and block start hour). Waveform tier, movement-regressed.")],
    "### rat5675 exploration": [("fig_p3x_5675",
        "Figure 9. Exploratory, not declared: rat5675 agonistic events split by focal role and event type, "
        "[0,1) s and centred windows. Left: mean RS/FS change; middle/right: RS&minus;FS contrast (circle: "
        "movement-regressed; diamond: raw) with the shift null 95%. Filled: uncorrected p &lt; .05.")],
}


def fix_lists(text: str) -> str:
    """python-markdown wants 4-space nesting and a blank line before a list."""
    out, prev = [], ""
    for line in text.splitlines():
        m = re.match(r"^( *)([-*]|\d+\.) ", line)
        if m:
            n = len(m.group(1))
            line = " " * (2 * n) + line[n:]
            if n == 0 and prev.strip() and not re.match(r"^ *([-*]|\d+\.) ", prev) \
                    and not prev.startswith(" "):
                out.append("")
        elif line.startswith("  ") and not line.startswith("    ") and prev.strip():
            line = "  " + line          # continuation lines of nested items
        if line.startswith("|") and prev.strip() and not prev.startswith("|"):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def superscripts(html: str) -> str:
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    return re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: f"<sup>{m.group(0).translate(sup)}</sup>", html)


def figure_html(name: str, caption: str, figdir: Path = OUT) -> str:
    uri = (figdir / f"{name}.png").as_uri()
    return (f'<figure><img src="{uri}" alt="{name}"><figcaption>{caption}</figcaption></figure>')


def main(argv=None) -> int:
    part3 = "--part3" in (sys.argv[1:] if argv is None else argv)
    base = OUT / "manifolds" if part3 else OUT
    figs = FIGS_P3 if part3 else FIGS
    title = "FS/RS change in behavioural subspaces" if part3 else "FS/RS cell types and CCG network"
    md = (base / "REPORT.md").read_text(encoding="utf-8")
    # split into sections at headings so figures land at the end of their section
    parts = re.split(r"(?m)^(?=#{1,3} )", md)
    body = []
    for sec in parts:
        html = markdown.markdown(fix_lists(sec), extensions=["tables", "sane_lists"])
        for key, fl in figs.items():
            if sec.startswith(key):
                html += "".join(figure_html(n, c, base) for n, c in fl)
        body.append(html)
    css = """
    @page { size: Letter; margin: 16mm 15mm 16mm 15mm; }
    body { font-family: 'Segoe UI', 'DejaVu Sans', Arial, sans-serif; font-size: 9.6pt;
           line-height: 1.38; color: #1d1d1d; }
    h1 { font-size: 16pt; margin: 0 0 8pt; line-height: 1.2; }
    h2 { font-size: 13pt; margin: 16pt 0 6pt; border-bottom: 1px solid #c8c8c8; padding-bottom: 2pt; }
    h3 { font-size: 11pt; margin: 13pt 0 4pt; break-after: avoid; }
    p { margin: 4pt 0; }
    ul, ol { margin: 3pt 0 3pt 0; padding-left: 16pt; }
    li { margin: 1.5pt 0; }
    code { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 8.6pt;
           background: #f2f2f2; padding: 0 2px; border-radius: 2px; }
    table { border-collapse: collapse; margin: 6pt 0 8pt; font-size: 8.6pt; break-inside: avoid; }
    th, td { border-bottom: 1px solid #dcdcdc; padding: 2.5pt 6pt; text-align: left; vertical-align: top; }
    th { border-bottom: 1.5px solid #8a8a8a; font-weight: 600; }
    tr:nth-child(even) td { background: #fafafa; }
    figure { margin: 10pt 0 12pt; break-inside: avoid; text-align: center; }
    figure img { max-width: 100%; max-height: 225mm; }
    figcaption { font-size: 8.4pt; color: #555; text-align: left; margin-top: 3pt; }
    """
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}"
            f"</title><style>{css}</style></head><body>{superscripts(''.join(body))}"
            f"</body></html>")
    src = SCRATCH / ("REPORT_part3.html" if part3 else "REPORT.html")
    src.write_text(html, encoding="utf-8")
    pdf = base / "REPORT.pdf"
    tmp = base / "REPORT_updated.pdf"
    # Edge exits 0 even when it cannot write, so print to a fresh name and move it into
    # place; if REPORT.pdf is open in a viewer (locked on Windows) keep the new name.
    tmp.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={tmp}", src.as_uri()],
                   check=True, timeout=180, capture_output=True)
    if not tmp.exists():
        raise RuntimeError(f"Edge wrote no PDF to {tmp}")
    try:
        tmp.replace(pdf)
    except PermissionError:
        print(f"  {pdf.name} is locked (open in a viewer?); new version left as {tmp.name}")
        pdf = tmp
    print(pdf, pdf.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
