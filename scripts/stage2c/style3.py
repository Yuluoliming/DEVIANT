"""Final (v3) paper-figure style: scripts/stage2b/hepstyle.py (mplhep CMS style, Petroff palettes, 'CMS Open Data' header,
inward ticks on 4 sides, x label right / y label top, fonts >= 9 pt) writing vector .pdf + 300 dpi .png to outputs/paper_figs_v3/.
No review history inside figures: provenance and history belong to the captions (outputs/paper_figs_v3/captions.md)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import hepstyle as H   # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402

H.PAPER = ROOT / "outputs" / "paper_figs_v3" / ("dev" if PP.DEV else "")
setup, header, label, finalize, save, plt, np = H.setup, H.header, H.label, H.finalize, H.save, H.plt, H.np
P6, P10 = H.PETROFF_6, H.PETROFF_10
BLUE, ORANGE, RED, PURPLE, GREY, VIOLET = P6
DEEPOR = P10[6]
