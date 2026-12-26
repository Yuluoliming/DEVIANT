"""Numerical consistency check of the workshop figures (paper_ml4ps/figs/*.pdf) against the frozen v3 figures.

Uses the functions of paper/figs/check_figs.py unchanged:
1. the frozen v3 figure code is run in memory (output redirected to a temporary directory) and compared pixel by pixel with the frozen PNG files;
2. every data element of each new panel is matched one to one with the elements of the corresponding v3 panel, tolerance 1e-12;
   the budget panel shows 9 of the 15 rows of v3: its rows are mapped back to the v3 rows, and all elements of these rows are compared;
3. layout: smallest type size >= 7.5 pt, width 5.5 in, no text outside the canvas, no overlapping text, no data outside the axes.
Writes paper_ml4ps/figs/consistency_check.{json,md}; exit code 1 on any failure.  python -B paper_ml4ps/figs/check_ml4ps_figs.py"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper" / "figs"))
sys.path.insert(0, str(HERE))
import check_figs as C                               # noqa: E402
import make_ml4ps_figs as N                          # noqa: E402
import numpy as np                                   # noqa: E402

MAP = [("fig2_3d_coverage", 0, "fig1_coverage", "a"), ("fig2_3d_coverage", 4, "fig1_coverage", "b"),
       ("fig3_tagger_shift_budget", 0, "fig2_loss_budget", "a"), ("fig3_tagger_shift_budget", 3, "fig2_loss_budget", "b"),
       ("fig4_toy_coverage_benchmark", 2, "fig3_pseudoexperiments", "a"), ("fig4_toy_coverage_benchmark", 0, "fig3_pseudoexperiments", "b")]


def rows_of(v, kind):
    """row number (nearest integer y) of an element, None for elements without a row (vertical line at zero)"""
    if kind in ("vline", "vspan"):
        return None
    y = np.asarray(v)[1::2]
    r = np.unique(np.rint(y))
    assert len(r) == 1, (kind, v)
    return int(r[0])


def budget(e_v3, e_new):
    """keep the v3 elements of the selected rows; move the new elements to the v3 row numbers"""
    n3, nn = len(N.V3ROWS), len(N.ROWS)
    y3 = {k: n3 - 1 - i for i, k in enumerate(N.V3ROWS)}
    to3 = {nn - 1 - i: y3[k] for i, (k, _) in enumerate(N.ROWS)}
    keep = set(to3.values())
    a = {k: [v for v in L if rows_of(v, k) is None or rows_of(v, k) in keep] for k, L in e_v3.items()}
    b = {}
    for k, L in e_new.items():
        for v in L:
            r = rows_of(v, k)
            w = v.copy()
            if r is not None:
                w[1::2] = to3[r] + (w[1::2] - r)
            b.setdefault(k, []).append(w)
    return {k: v for k, v in a.items() if v}, b


def main():
    D = N.P.load()
    with tempfile.TemporaryDirectory() as tmp:
        old, pix = C.frozen_figures(tmp)
        new = {name: N.build(D, name) for name in N.FIGS}
        lay = {name: C.layout(f) for name, (f, _) in new.items()}
        panels, good = [], all(p["max_pixel_difference"] == 0 for p in pix.values())
        for f0, i, f1, k in MAP:
            ax0, ax1 = old[f0].axes[i], new[f1][1][k]
            e0, e1 = C.elements(ax0), C.elements(ax1)
            o1 = C.outside(ax1, e1)
            o0 = C.outside(ax0, e0)
            sub = (f1, k) == ("fig2_loss_budget", "b")
            if sub:
                e0, e1 = budget(e0, e1)
            r, ok = C.compare(e0, e1)
            good &= ok and o1 <= o0
            panels.append(dict(v3=f"{f0}[{i}]", new=f"{f1}({k})", ok=ok, subset_of_rows=sub, elements=r, vertices_outside_axes=dict(v3=o0, new=o1)))
    good &= all(v["min_font_pt"] >= 7.5 and abs(v["width_in"] - 5.5) < 1e-9 and not v["text_outside_canvas"] and not v["text_overlaps"] for v in lay.values())
    n = sum(e["matched"] for p in panels for e in p["elements"].values())
    files = {f"{k}.pdf": hashlib.sha256((HERE / f"{k}.pdf").read_bytes()).hexdigest() for k in N.FIGS if (HERE / f"{k}.pdf").exists()}
    rep = dict(ok=bool(good), tolerance=C.TOL, n_elements_matched=n, frozen_render=pix, layout=lay, panels=panels, pdf_sha256=files)
    (HERE / "consistency_check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    L = ["# Consistency check: paper_ml4ps/figs against the frozen v3 figures", "",
         f"Produced by `paper_ml4ps/figs/check_ml4ps_figs.py`. Overall: **{'PASS' if good else 'FAIL'}**; {n} data elements compared one by one, tolerance {C.TOL:g}.", "",
         "## Frozen v3 code re-run in memory vs frozen PNG files", "", "| figure | same size | largest pixel difference |", "|---|---|---|"]
    L += [f"| {k} | {v['same_shape']} | {v['max_pixel_difference']} |" for k, v in pix.items()]
    L += ["", "## Data elements per panel", "", "| v3 panel | new panel | elements v3 / new / matched | largest difference | result |", "|---|---|---|---|---|"]
    for p in panels:
        e = p["elements"].values()
        L.append(f"| {p['v3']}{' (9 of 15 rows)' if p['subset_of_rows'] else ''} | {p['new']} | {sum(x['v3'] for x in e)} / {sum(x['new'] for x in e)} / {sum(x['matched'] for x in e)} | "
                 f"{max([x['max_abs_diff'] for x in e] or [0]):.1e} | {'ok' if p['ok'] else 'DIFFERENT'} |")
    L += ["", "## Layout of the new figures", "", "| figure | width [in] | smallest type [pt] | text outside canvas | overlapping text |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['width_in']} | {v['min_font_pt']} | {len(v['text_outside_canvas'])} | {len(v['text_overlaps'])} |" for k, v in lay.items()]
    L += ["", "Type sizes are nominal sizes at print width; subscripts and superscripts are typeset smaller, as in the text."]
    (HERE / "consistency_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("PASS" if good else "FAIL", n, "elements")
    for p in panels:
        e = p["elements"].values()
        print(p["v3"], "->", p["new"], p["ok"], sum(x["v3"] for x in e), sum(x["new"] for x in e), sum(x["matched"] for x in e), max([x["max_abs_diff"] for x in e]), p["vertices_outside_axes"],
              {k: v for k, v in p["elements"].items() if not v["ok"]})
    for k, v in lay.items():
        print(k, v["width_in"], v["min_font_pt"], v["text_outside_canvas"], v["text_overlaps"][:6])
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
