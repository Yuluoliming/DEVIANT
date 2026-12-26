"""Generator truth for MiniAOD: production vertices of final-state particles.

packedGenParticles carry no vertex (all (0,0,0)) and store rapidity, not eta.  Each one has a reference to its
nearest ancestor kept in prunedGenParticles; the particle was produced where that ancestor decayed:

  * ancestor has daughters in prunedGenParticles  -> their (common) production vertex is the decay point;
  * ancestor is a weakly decaying b/c hadron or tau with no stored daughter -> the decay point is somewhere
    on its line of flight: vertex = V_prod(hadron) + L * p_hat(hadron), L unknown ("ambiguous");
  * otherwise (parton, strongly decaying resonance) -> its own production vertex.

A particle is "signal" if a long-lived scalar S (pdgId +-9000006; H -> S anti-S) is among its ancestors.
"""
from __future__ import annotations

import numpy as np

S_PDGID = 9000006
CTAU_CM = {  # weakly decaying heavy-flavour hadrons and tau (PDG 2024), c*tau in cm
    411: 0.03118, 421: 0.01229, 431: 0.01499, 4122: 0.00606, 4232: 0.01360, 4132: 0.00461, 4332: 0.00805,
    511: 0.04551, 521: 0.04911, 531: 0.04527, 541: 0.01536, 5122: 0.04407, 5132: 0.04680, 5232: 0.04650,
    5332: 0.04800, 15: 0.008703,
}
WEAK = np.array(sorted(CTAU_CM))

CAT_SIG_FRAG, CAT_SIG_HF_KNOWN, CAT_SIG_HF_AMBIG, CAT_BKG, CAT_BKG_AMBIG = 0, 1, 2, 3, 4


def is_heavy_flavour_hadron(pid) -> np.ndarray:
    a = np.abs(np.asarray(pid))
    meson = (a // 100 % 10 >= 4) & (a < 1000) & (a >= 100)
    baryon = (a // 1000 % 10 >= 4) & (a >= 1000) & (a < 10000)
    return meson | baryon


def pruned_node_info(pid, vtx, dau, mom):
    """Per prunedGenParticle: decay vertex (NaN if unknown), ambiguous flag, nearest S ancestor (or itself),
    nearest weakly-decaying heavy-flavour ancestor-or-self."""
    n = len(pid)
    apid = np.abs(pid)
    weak = np.isin(apid, WEAK)
    dvtx = np.full((n, 3), np.nan)
    ambig = np.zeros(n, bool)
    for j in range(n):
        if len(dau[j]):
            d = dau[j][(dau[j] >= 0) & (dau[j] < n)]
            if len(d):
                dvtx[j] = vtx[d[0]]
                continue
        if weak[j]:
            ambig[j] = True
        else:
            dvtx[j] = vtx[j]
    anc_s = np.full(n, -2)          # -2 = not computed
    anc_hf = np.full(n, -2)

    def walk(j, arr, test, depth=0):
        if arr[j] != -2:
            return arr[j]
        if test(j):
            arr[j] = j; return j
        arr[j] = -1                # provisional (cycle guard)
        if depth > 200:
            return -1
        for m in mom[j]:
            if 0 <= m < n:
                r = walk(int(m), arr, test, depth + 1)
                if r >= 0:
                    arr[j] = r; return r
        return -1

    for j in range(n):
        walk(j, anc_s, lambda k: abs(pid[k]) == S_PDGID)
        walk(j, anc_hf, lambda k: bool(weak[k]))
    return dvtx, ambig, anc_s, anc_hf


def final_state_truth(mother, pr_pid, pr_vtx, pr_pt, pr_eta, pr_phi, pr_m, dau, mom):
    """Truth production point for final-state particles whose nearest pruned ancestor index is `mother`.

    Returns dict of arrays (one entry per final-state particle):
      vx, vy, vz     production vertex (for ambiguous ones: production vertex of the decaying hadron)
      cat            CAT_* code
      s_idx          pruned index of the S ancestor (-1 if none)
      amb_*          hadron line of flight for ambiguous ones: eta, phi, beta-gamma*c*tau [cm]
      hf_pid         pdgId of the nearest weakly decaying b/c hadron ancestor (0 if none)
    """
    n = len(pr_pid)
    dvtx, ambig, anc_s, anc_hf = pruned_node_info(pr_pid, pr_vtx, dau, mom)
    m = np.asarray(mother, np.int64)
    ok = (m >= 0) & (m < n)
    mm = np.where(ok, m, 0)
    x = np.where(ok[:, None], dvtx[mm], np.nan)
    amb = ok & ambig[mm]
    x[amb] = pr_vtx[mm[amb]]
    s_idx = np.where(ok, anc_s[mm], -1)
    hf = np.where(ok, anc_hf[mm], -1)
    sig = s_idx >= 0
    cat = np.where(sig, np.where(amb, CAT_SIG_HF_AMBIG, np.where(hf >= 0, CAT_SIG_HF_KNOWN, CAT_SIG_FRAG)),
                   np.where(amb, CAT_BKG_AMBIG, CAT_BKG)).astype(np.int8)
    a_pid = np.abs(pr_pid[mm])
    ctau = np.array([CTAU_CM.get(int(a), 0.0) for a in a_pid])
    p = pr_pt[mm] * np.cosh(np.clip(pr_eta[mm], -20, 20))
    bgct = np.where(amb, p / np.maximum(pr_m[mm], 1e-3) * ctau, 0.0)
    return dict(vx=x[:, 0], vy=x[:, 1], vz=x[:, 2], cat=cat, s_idx=s_idx.astype(np.int16),
                amb_eta=np.where(amb, pr_eta[mm], 0.0).astype(np.float32),
                amb_phi=np.where(amb, pr_phi[mm], 0.0).astype(np.float32),
                amb_bgct=bgct.astype(np.float32),
                hf_pid=np.where(hf >= 0, pr_pid[np.maximum(hf, 0)], 0).astype(np.int32),
                mother_pid=np.where(ok, pr_pid[mm], 0).astype(np.int32))
