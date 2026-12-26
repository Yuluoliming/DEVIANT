"""Fix the self-built K_S0 geometric cuts on DY MC only (the 'train' third, event % 3 == 1), before any data are looked at.
Signal = sideband-subtracted K_S0 (signal window |m - M_KS| < 10 MeV, sidebands 445-465 and 530-550 MeV, linear background),
generator weights as signs (|w| is the same for every event of this sample).
Rules, per r bin (4.4-7.3, 7.3-10.2, 10.2-25.5 cm), applied in this order:
  DOCA_3D  < c_doca   keeps 99% of the signal  (N-1: measured with cos2D and min leg significance at tight values)
  cos2D    > c_cos    keeps 99% of the signal  (N-1, same)
  min(|dxy|/sigma of the two legs) > c_sig  : scanning upward on a 0.25 grid, the last value before the signal kept
                      (after the DOCA and cos2D cuts) first drops below 95%
  shared tracks: candidates ranked by DOCA (mass-blind), a track used once per event
No vertex fit and no vertex chi2 anywhere.
python scripts/ks_calibrate.py [--out NEW_FILE]  ->  configs/ks_cuts_0b.json (refuses to overwrite: that file is frozen)"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import guard_write   # noqa: E402

KS = ROOT / "outputs" / "gate0" / "ks"
OUT_DEFAULT = ROOT / "configs" / "ks_cuts_0b.json"
M_KS = 0.497611
RBINS = [(4.4, 7.3), (7.3, 10.2), (10.2, 25.5)]
SIGWIN, SB = 0.010, ((0.445, 0.465), (0.530, 0.550))
SBSCALE = 2 * SIGWIN / sum(b - a for a, b in SB)


def sig_weights(m, w):
    """Per-candidate weight for sideband subtraction: +w in the signal window, -SBSCALE*w in the sidebands, 0 elsewhere."""
    s = np.abs(m - M_KS) < SIGWIN
    b = np.zeros(len(m), bool)
    for lo, hi in SB:
        b |= (m > lo) & (m < hi)
    return np.where(s, w, np.where(b, -SBSCALE * w, 0.0)), s, b


def upper_cut(x, ws, keep):
    o = np.argsort(x)
    c = np.cumsum(ws[o]) / ws.sum()
    i = np.searchsorted(c, keep)                       # first index where cumulative signal >= keep
    return float(x[o][min(i, len(o) - 1)])


def lower_cut(x, ws, keep):
    return -upper_cut(-x, ws, keep)


def main(out_path: Path = OUT_DEFAULT):
    guard_write(out_path)                              # the frozen cuts can never be rewritten by a rerun
    files = sorted(KS.glob("dy_amcnlo_*.parquet"))     # explicit sample: aMC@NLO 35668 only, never the LO 35670 skims
    C = pd.concat([pd.read_parquet(f).assign(file=f.stem) for f in files])
    C = C[C.third == 1]                                # DY 'train' third only
    C = C[(C.pt1 > 1) & (C.pt2 > 1)]
    w = np.sign(C.weight.to_numpy())
    cuts, report = [], []
    for lo, hi in RBINS:
        k = ((C.r >= lo) & (C.r < hi)).to_numpy()
        d, ww = C[k], w[k]
        ws, sw, bw = sig_weights(d.mass.to_numpy(), ww)
        doca, cos, smin = d.doca.to_numpy(), d.cos2d.to_numpy(), np.minimum(d.sig1.to_numpy(), d.sig2.to_numpy())
        # N-1 quantiles at high purity: the other cuts at tight reference values (cos2D > 0.9995, min leg significance > 3),
        # then once more with the fitted cos2D cut
        ref_sig = smin > 3.0
        c_doca = upper_cut(doca[ref_sig & (cos > 0.9995)], ws[ref_sig & (cos > 0.9995)], 0.99)
        c_cos = lower_cut(cos[ref_sig & (doca < c_doca)], ws[ref_sig & (doca < c_doca)], 0.99)
        c_doca = upper_cut(doca[ref_sig & (cos > c_cos)], ws[ref_sig & (cos > c_cos)], 0.99)
        k2 = (doca < c_doca) & (cos > c_cos)
        tot = ws[k2].sum()
        c_sig, scan, stopped = 0.0, [], False
        for s in np.arange(0, 10.01, 0.25):
            keep = ws[k2 & (smin > s)].sum() / tot
            bkg = SBSCALE * np.abs(ww[k2 & bw & (smin > s)]).sum()
            scan.append(dict(cut=float(s), keep=float(keep), bkg_in_window=float(bkg)))
            if keep < 0.95:
                stopped = True
            if not stopped:
                c_sig = float(s)
        k3 = k2 & (smin > c_sig)
        s0 = ws.sum()
        b_all = SBSCALE * np.abs(ww[bw]).sum(); b_fin = SBSCALE * np.abs(ww[k3 & bw]).sum()
        cuts.append(dict(r=[lo, hi], doca_max=round(c_doca, 4), cos2d_min=round(c_cos, 6), legsig_min=c_sig))
        report.append(dict(r=[lo, hi], candidates=int(k.sum()), signal_weighted=float(s0), signal_kept=float(ws[k3].sum() / s0),
                           bkg_in_window_before=float(b_all), bkg_in_window_after=float(b_fin),
                           SB_window_before=float(s0 / max(b_all, 1e-9)), SB_window_after=float(ws[k3].sum() / max(b_fin, 1e-9)),
                           legsig_scan=scan))
        print(f"r {lo:5.1f}-{hi:5.1f}: DOCA < {c_doca:.4f} cm, cos2D > {c_cos:.6f}, min leg |dxy|/sigma > {c_sig:.2f}; "
              f"signal kept {ws[k3].sum() / s0:.3f}, window S/B {s0 / max(b_all, 1e-9):.2f} -> {ws[k3].sum() / max(b_fin, 1e-9):.2f}")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), inputs=[f.name for f in files], sample="DY aMC@NLO, event % 3 == 1 (train)",
               legs="both highPurity, pT > 1 GeV, |eta| < 2.4 (pT > 0.7 GeV subset uses the same cuts)",
               rules=__doc__.split("Rules, per r bin")[1].split("python scripts")[0].strip(), cuts=cuts, calibration=report)
    guard_write(out_path)
    out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    main(ap.parse_args().out)
