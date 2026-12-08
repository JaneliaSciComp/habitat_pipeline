"""results/feature_manifolds/REPORT.md + figures -> REPORT.pdf (markdown -> HTML -> headless Edge).

    python -m analysis.feature_manifolds.make_report_pdf
"""
import re
import subprocess
import sys

import markdown

from analysis.cell_type_network.make_report_pdf import EDGE, figure_html, fix_lists, superscripts
from analysis.feature_manifolds.run_feature_manifolds import CACHE, OUT

FIGS = {
    "### Unique encoding": [("fig_fm_encoding",
        "Figure 1. Cross-validated variance explained per unit. Violins: distribution over units (white "
        "line: median). Top row (orange): all feature groups jointly, full model minus the time-in-session "
        "nuisance (diamond: mean; descriptive). Other rows: unique R&sup2; of each group; circle: mean over "
        "units (filled: q_family &lt; .05, family 27); grey bar: 95th percentile of the mean under its "
        "1000-shift null. Right: units whose own shift p &lt; .05 (5% by chance). asinh axis, linear "
        "within &plusmn;3&middot;10<sup>-4</sup>; values outside [&minus;0.03, 0.5] drawn at the edge.")],
    "### Subspace overlap": [("fig_fm_overlap",
        "Figure 2. Cross-half alignment index between the unique subspaces of each pair of groups "
        "(numbers; 0 orthogonal, 1 identical), coloured by log2 of the ratio to the mean alignment of "
        "random subspaces drawn from the activity covariance. Diagonal: each group's own split-half "
        "ceiling. *: q_family &lt; .05 (family 28).")],
    "### Unit sharing": [("fig_fm_sharing",
        "Figure 3. Cross-half within-rate-stratum Spearman correlation across units between two groups' "
        "unique R&sup2; (blue: different units; orange: the same units); right: specialisation index "
        "against its permutation null (grey 95%; tick 1/G = fully mixed). *, filled: q_family &lt; .05."),
                         ("fig_fm_multiplicity",
        "Figure 4. Number of groups each unit encodes (own shift-null BH q &lt; .05 within rat and "
        "group; bars) against the independence expectation within rate strata (circles). Descriptive.")],
}


def main() -> int:
    md = (OUT / "REPORT.md").read_text(encoding="utf-8")
    body = []
    for sec in re.split(r"(?m)^(?=#{1,3} )", md):
        html = markdown.markdown(fix_lists(sec), extensions=["tables", "sane_lists"])
        for key, fl in FIGS.items():
            if sec.startswith(key):
                html += "".join(figure_html(n, c, OUT) for n, c in fl)
        body.append(html)
    from analysis.cell_type_network import make_report_pdf as base
    src_css = re.search(r'css = """(.*?)"""', open(base.__file__, encoding="utf-8").read(), re.S).group(1)
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Feature manifolds</title>"
            f"<style>{src_css}</style></head><body>{superscripts(''.join(body))}</body></html>")
    CACHE.mkdir(parents=True, exist_ok=True)
    src = CACHE / "REPORT.html"
    src.write_text(html, encoding="utf-8")
    pdf, tmp = OUT / "REPORT.pdf", OUT / "REPORT_updated.pdf"
    tmp.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={tmp}", src.as_uri()],
                   check=True, timeout=180, capture_output=True)
    if not tmp.exists():
        raise RuntimeError(f"Edge wrote no PDF to {tmp}")
    try:
        tmp.replace(pdf)
    except PermissionError:
        print(f"  {pdf.name} is locked; new version left as {tmp.name}")
        pdf = tmp
    print(pdf, pdf.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
