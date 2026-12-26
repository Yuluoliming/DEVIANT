"""Stage 2B: vector re-export of Fig 1 v2.1 and Fig 2 v2 in the paper style (hepstyle / hep-plotting skill), same data and
layout code: scripts/stage2/make_fig1_v2p1.py and make_fig2_v2.py are imported unchanged; only rcParams, the series colours
(Petroff), the 'CMS Open Data' header, tick / label conventions, the minimum font size and the output (pdf + 300 dpi png in
outputs/paper_figs/) differ.
python scripts/stage2b/paper_restyle.py  ->  outputs/paper_figs/fig1_v2p1_calibration_extrapolation.{pdf,png}, fig2_v2_3d_coverage.{pdf,png}"""
import sys
from pathlib import Path

import matplotlib.figure

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import hepstyle as HS   # noqa: E402

_orig = matplotlib.figure.Figure.savefig


def fig1_hook(fig):
    for ax in fig.axes:
        if ax.get_title(loc="left").startswith("(c4)") and ax.get_legend() is not None:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.9)
            lg = ax.get_legend()
            lg.set_bbox_to_anchor((0.5, 1.0), transform=ax.transAxes)


def run(module, stem, header_y, hook=None):
    def patched(fig, *a, **k):
        if hook:
            hook(fig)
        HS.finalize(fig)
        HS.header(fig, y=header_y)
        for p in HS.save.__wrapped__(fig, stem) if hasattr(HS.save, "__wrapped__") else _save(fig, stem):
            print("wrote", p)
    matplotlib.figure.Figure.savefig = patched
    try:
        module.main()
    finally:
        matplotlib.figure.Figure.savefig = _orig


def _save(fig, stem):
    HS.PAPER.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, kw in (("pdf", {}), ("png", dict(dpi=300))):
        p = HS.PAPER / f"{stem}.{ext}"
        _orig(fig, p, bbox_inches="tight", pad_inches=0.06, **kw)
        out.append(p)
    return out


def main():
    import make_fig1_v2p1 as F1
    import make_fig2_v2 as F2
    HS.setup(11.0)
    F1.SER = [HS.PETROFF_6[0], HS.PETROFF_6[1], HS.PETROFF_6[3]]
    F1.CRIT = HS.PETROFF_6[2]
    F2.BLUE, F2.ORANGE = HS.PETROFF_6[0], HS.PETROFF_10[6]
    run(F1, "fig1_v2p1_calibration_extrapolation", 0.925, fig1_hook)
    HS.setup(11.0)
    run(F2, "fig2_v2_3d_coverage", 0.93)


if __name__ == "__main__":
    main()
