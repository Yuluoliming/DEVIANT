"""Stage 2C downstream machinery (configs/stage2c_rules.json 'downstream', frozen).

Built on the Stage 2B evaluator (scripts/stage2b/ds2b.py, imported unchanged: frozen joint models, Stage 2B thresholds, literal
copula, coupled reference) with
  views       all / c tau = 10 mm / c tau = 100 mm signal jets, raw mixture or production modes equally weighted (every
              (mode, c tau) cell of a view carries the same total weight); background has the single view 'all'
  params      deviant.iface2c.V2cParams from a v2p2 replica dict (its own beta, binned vector, shrunk map, density), any
              bounded p or the unbounded stress variant, slope switch A / B, eps_abs on every track
python: from ds2c import Down2C, params_from"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import ds2b                         # noqa: E402
import summarize_v2 as SV           # noqa: E402
from deviant import iface2 as IF    # noqa: E402
from deviant import iface2c as I2C  # noqa: E402

VIEWS = ("all", "ct10", "ct100", "all_eq", "ct10_eq", "ct100_eq")


def view_weights(J, w):
    """{view: weight array (0 outside the view)}; '_eq': every (mode, c tau) cell of the view gets the same total weight."""
    out = {"all": w.copy()}
    if "ctau" not in J:
        return out
    ct, mode = J.ctau.to_numpy(), J["mode"].to_numpy()
    for tag, sel in (("ct10", ct == 10), ("ct100", ct == 100)):
        out[tag] = np.where(sel, w, 0.0)
    for tag, sel in (("all", np.ones(len(J), bool)), ("ct10", ct == 10), ("ct100", ct == 100)):
        we = np.zeros(len(J))
        cells = sorted({(m, c) for m, c, s in zip(mode, ct, sel) if s})
        for m, c in cells:
            k = sel & (mode == m) & (ct == c)
            we[k] = w[k] / w[k].sum()
        out[f"{tag}_eq"] = we * (w[sel].sum() / max(we.sum(), 1e-30))
    return out


class Down2C(ds2b.Downstream):
    def __init__(self, mass, sets=ds2b.JOINT, M=None, sample=None, base=ds2b.BASE):
        super().__init__(mass, sets=sets, M=M, sample=sample, base=base)
        self.VW = view_weights(self.J, self.w)

    def effs(self, keep, X=None, P=None):
        ok, S = self.score_cached(keep) if X is None and P is None else ds2b.score(self.M, self.J, X, P, keep)
        out = {}
        for v, w in self.VW.items():
            sw = np.sum(w)
            out[v] = {m: {wp: np.array([np.sum(w * (ok & (S[m][k] > self.thr[m][wp][k]))) / sw for k in range(5)]) for wp in ("B", "S")}
                      for m in S}
        return out

    def rel(self, e, e0):
        return {v: ds2b.Downstream.rel(self, e[v], e0[v]) for v in e}

    def delta(self, s, rho=0.0, grouping="cell", salt=0):
        a = np.minimum(self.base * s, 1.0)
        keep = ds2b.CO.keep(a, rho, self.groups(grouping) if rho > 0 else None, self.TR.track_keys, salt=salt)
        e = self.effs(keep)
        out = self.rel(e, self.eps_ref(rho, grouping, salt))
        out["clipped_fraction"] = float(np.mean(self.base * s > 1.0))
        return out

    def eps_ref(self, rho=0.0, grouping="cell", salt=0):
        key = (round(self.base, 6), round(rho, 6), grouping if rho > 0 else "cell", salt)
        if key not in self.ref:
            a = np.minimum(self.base * np.ones(self.TR.n), 1.0)
            self.ref[key] = self.effs(ds2b.CO.keep(a, rho, self.groups(grouping) if rho > 0 else None, self.TR.track_keys, salt=salt))
        return self.ref[key]

    def st(self, prm):
        return I2C.per_track_s(prm, self.TR, self.r_true, self.pt, self.n)


def vkey(v):
    return "nom" if v in ("nom", None) else f"p{int(v)}"


def params_from(R, v, switch="A", eps_abs=0.0, fit=None, iso=None, slopes=True, sparse=None, d0e=None):
    """V2cParams of variant v ('nom' or p) of replica dict R (b = 0 or a bootstrap replica); fit / iso override the fit names
    (e.g. sideband or rho-grid fits)."""
    nm = vkey(v)
    f = R["fits"][fit or nm]
    b1 = R["iso"][iso or nm]["beta1"]
    names = ["beta[1]"] + list(f["names"])
    x = np.r_[b1, f["x"]]
    if d0e is None:
        Jf, _ = ds2b.s2b.interface()
        d0e = {int(k): np.asarray(vv) for k, vv in Jf["cells"]["d0_edges_cm"].items()}
    T, beta = IF.table_from(names, x, d0e)
    if not slopes:
        beta = np.zeros(4)
    m = np.nan_to_num(np.asarray(R[f"spatial_{nm}"]["m_shrunk"], float), nan=1.0).copy()
    m[0] = 1.0
    view = dict(R, drnd=R[f"drnd_{nm}"])
    DR, err, nmean, yM, _, _ = SV.dens(view)
    gam = SV.gammas(DR, err, nmean)
    gam = np.nan_to_num(gam, nan=0.0)
    dens = IF.density_table(DR, yM, nmean, gam)
    return I2C.V2cParams(T=T, beta=beta, m=m, dens=dens, eps_abs=eps_abs, p=None if v == "nom" else float(v), switch=switch, sparse=sparse)
