"""Generate paper/figs/fig01_coverage_rev6.{pdf,png} with updated R5/R3 legend wording.

Imports paper/figs/make_paper_figs.py unchanged, calls fig_coverage(D) unchanged so every
plotted data element is identical to fig01_coverage.pdf, replaces only the two R5/R3 legend
labels to match the two-layer >=50% criterion, verifies layout and TrueType font embedding,
and writes fig01_coverage_rev6.{pdf,png} without modifying any protected file.
"""
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "src", ROOT / "scripts" / "stage2c", ROOT / "scripts" / "stage2b"):
    sys.path.insert(0, str(p))

import check_figs as CF  # noqa: E402
import make_paper_figs as M  # noqa: E402


def main():
    D = M.load()
    fig, axes = M.build(D, "fig01_coverage")
    leg = fig.legends[0]
    texts = leg.get_texts()
    assert texts[0].get_text().startswith("R5:"), texts[0].get_text()
    assert texts[1].get_text().startswith("R3:"), texts[1].get_text()
    texts[0].set_text("R5: ≥ 50% of tracks pass both\n2D and 3D data K$^0_S$ thresholds")
    texts[1].set_text("R3: ≥ 50% of tracks outside 2D\ngrid or below its net threshold")
    lay = CF.layout(fig)
    assert lay["min_font_pt"] >= 7.5, lay
    assert not lay["text_outside_canvas"], lay["text_outside_canvas"]
    assert not lay["text_overlaps"], lay["text_overlaps"]
    pdf_path = HERE / "fig01_coverage_rev6.pdf"
    png_path = HERE / "fig01_coverage_rev6.png"
    fig.savefig(pdf_path, metadata=dict(CreationDate=None))
    fig.savefig(png_path, dpi=300)
    M.plt.close(fig)
    out = subprocess.run(["pdffonts", str(pdf_path)], capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()[2:]
    assert lines, out
    for ln in lines:
        assert "Type 3" not in ln, ln
        assert ln.split()[-5] == "yes", ln
    print("PASS fig01_coverage_rev6", lay, "fonts =", len(lines))


if __name__ == "__main__":
    main()
