"""Numerical consistency check of the paper figures (paper/figs/*.pdf) against the frozen v3 figures.

1. The frozen v3 figure code is imported unchanged and run in memory; its output directory is redirected to a temporary directory and
   the result is compared pixel by pixel with the frozen PNG files, so that the captured artists are those of the frozen figures.
2. Every data element (marker and line vertices, error-bar segments, bars, bands, histogram outlines, map cells, reference lines) of
   every v3 panel is compared with the elements of the corresponding panel of the new figure, in data coordinates.
3. Layout: smallest type size, text inside the canvas, text-text overlaps, data outside the axis range.
Writes paper/figs/consistency_check.{json,md}; exit code 1 on any failure.  python -B paper/figs/check_figs.py"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "src", ROOT / "scripts" / "stage2c", ROOT / "scripts" / "stage2b"):
    sys.path.insert(0, str(p))
import make_paper_figs as N                          # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib import collections as mc             # noqa: E402
from matplotlib import patches as mp                 # noqa: E402
from matplotlib.text import Text                     # noqa: E402
from PIL import Image                                # noqa: E402

TOL = 1e-12
V3 = ROOT / "outputs" / "paper_figs_v3"
MAP = [  # (v3 figure, axes index in creation order, new figure, panel)
    ("fig1a_calibration_sf_map", 0, "fig02_track_factors", "a"), ("fig1a_calibration_sf_map", 1, "fig02_track_factors", "b"),
    ("fig1a_calibration_sf_map", 2, "fig02_track_factors", "c"), ("fig1a_calibration_sf_map", 3, "fig02_track_factors", "d"),
    ("fig1a_calibration_sf_map", 4, "fig03_calibration_checks", "a"), ("fig1a_calibration_sf_map", 5, "fig03_calibration_checks", "b1"),
    ("fig1a_calibration_sf_map", 6, "fig03_calibration_checks", "b2"), ("fig1a_calibration_sf_map", 7, "fig03_calibration_checks", "c"),
    ("fig1a_calibration_sf_map", 8, "fig03_calibration_checks", "d"),
    ("fig1b_extrapolation_closure", 0, "fig04_heldout", "a"), ("fig1b_extrapolation_closure", 1, "fig04_heldout", "b"),
    ("fig1b_extrapolation_closure", 2, "fig04_heldout", "c"), ("fig1b_extrapolation_closure", 3, "fig04_heldout", "d"),
    ("fig1b_extrapolation_closure", 4, "fig05_closure", "a"), ("fig1b_extrapolation_closure", 5, "fig05_closure", "b"),
    ("fig2_3d_coverage", 0, "fig01_coverage", "a"), ("fig2_3d_coverage", 1, "fig01_coverage", "b"), ("fig2_3d_coverage", 4, "fig01_coverage", "c"),
    ("fig3_tagger_shift_budget", 0, "fig06_track_loss", "a"), ("fig3_tagger_shift_budget", 1, "fig06_track_loss", "b"),
    ("fig3_tagger_shift_budget", 2, "fig06_track_loss", "c"), ("fig3_tagger_shift_budget", 3, "fig07_budget", "a"),
    ("fig3_tagger_shift_budget", 4, "fig07_budget", "b"), ("fig3_tagger_shift_budget", 5, "fig06_track_loss", "d"),
    ("fig4_toy_coverage_benchmark", 0, "fig08_pseudoexperiments", "a"), ("fig4_toy_coverage_benchmark", 1, "fig08_pseudoexperiments", "b"),
    ("fig4_toy_coverage_benchmark", 2, "fig08_pseudoexperiments", "c"), ("fig4_toy_coverage_benchmark", 3, "fig08_pseudoexperiments", "d"),
    ("fig4_toy_coverage_benchmark", 4, "fig10_pseudoexperiments_app", "a"), ("fig4_toy_coverage_benchmark", 5, "fig09_scale", "a"),
    ("fig4_toy_coverage_benchmark", 6, "fig09_scale", "b"), ("fig4_toy_coverage_benchmark", 7, "fig10_pseudoexperiments_app", "b")]


def elements(ax):
    """{kind: [flat data-coordinate vectors]} of everything drawn in data coordinates (or as a span / reference line)."""
    out = {}
    td = ax.transData

    def add(kind, v):
        v = np.asarray(v, float).ravel()
        out.setdefault(kind, []).append(v)
    for ln in ax.lines:
        t, xy = ln.get_transform(), np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
        if len(xy) == 0 or ln.get_gid() == "layout":           # row separators of the new layout, not data
            continue
        if t == td:
            for v in xy:
                add("vertex", v)
        elif t == ax.get_yaxis_transform(which="grid"):
            add("hline", xy[0, 1])
        elif t == ax.get_xaxis_transform(which="grid"):
            add("vline", xy[0, 0])
    for c in ax.collections:
        if isinstance(c, mc.LineCollection):
            for s in c.get_segments():
                add("segment", s)
        elif hasattr(c, "get_coordinates"):
            a = np.ma.filled(np.ma.asarray(c.get_array(), float), -1.0).ravel()
            co = np.asarray(c.get_coordinates(), float)
            add("mesh_edges_x", co[0, :, 0])
            add("mesh_edges_y", co[:, 0, 1])
            for v in a:
                add("mesh_cell", v)
        elif isinstance(c, mc.PolyCollection):
            for p in c.get_paths():
                for v in p.vertices:
                    add("band_vertex", v)
    for p in ax.patches:
        if isinstance(p, mp.Rectangle):
            t = p.get_data_transform()
            b = p.get_bbox()
            if t == td:
                add("bar", [b.x0, b.y0, b.x1, b.y1])
            elif t == ax.get_yaxis_transform(which="grid"):
                add("hspan", sorted([b.y0, b.y1]))
            elif t == ax.get_xaxis_transform(which="grid"):
                add("vspan", sorted([b.x0, b.x1]))
        elif isinstance(p, mp.Polygon):
            for v in p.get_xy():
                add("histogram_vertex", v)
    return out


def compare(a, b):
    """match every element of a with a distinct element of b (multiset); return counts and the largest absolute difference."""
    res, ok = {}, True
    for k in sorted(set(a) | set(b)):
        A, B = a.get(k, []), b.get(k, [])
        r = dict(v3=len(A), new=len(B), matched=0, max_abs_diff=0.0)
        if k in ("mesh_cell",):                       # ordered comparison
            x, y = np.concatenate(A) if A else np.zeros(0), np.concatenate(B) if B else np.zeros(0)
            if x.shape == y.shape:
                r.update(matched=int((np.abs(x - y) <= TOL).sum()), max_abs_diff=float(np.abs(x - y).max()) if len(x) else 0.0)
        elif A and B:
            used = np.zeros(len(B), bool)
            for v in A:
                same = [j for j in range(len(B)) if not used[j] and len(B[j]) == len(v)]
                if not same:
                    continue
                M = np.array([B[j] for j in same])
                dif = np.where(np.isnan(M) & np.isnan(v), 0.0, np.abs(M - v))
                dif = np.where(np.isnan(dif), np.inf, dif).max(1)
                j = int(dif.argmin())
                if dif[j] <= TOL * max(1.0, np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1.0):
                    used[same[j]] = True
                    r["matched"] += 1
                    r["max_abs_diff"] = max(r["max_abs_diff"], float(dif[j]))
        r["ok"] = r["matched"] == r["v3"] == r["new"]
        ok &= r["ok"]
        res[k] = r
    return res, ok


def outside(ax, el):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    n = 0
    for k in ("vertex",):
        for v in el.get(k, []):
            if np.isfinite(v).all() and not (min(x0, x1) - 1e-9 <= v[0] <= max(x0, x1) + 1e-9 and min(y0, y1) - 1e-9 <= v[1] <= max(y0, y1) + 1e-9):
                n += 1
    return n


def frozen_figures(tmp):
    import hepstyle as H
    import style3 as S
    H.PAPER = Path(tmp)
    real, figs = S.save, {}

    def save(fig, name):
        r = real(fig, name)
        figs[name] = fig
        return r
    S.save = save
    close = N.plt.close
    N.plt.close = lambda *a, **k: None
    import make_fig1_v3
    import make_fig2_v3
    import make_fig3_v3
    import make_fig4_v3
    for m in (make_fig1_v3, make_fig2_v3, make_fig3_v3, make_fig4_v3):
        m.main()
    N.plt.close = close
    pix = {}
    for name in figs:
        a, b = (np.asarray(Image.open(d / f"{name}.png").convert("RGB"), np.int16) for d in (Path(tmp), V3))
        same = a.shape == b.shape
        pix[name] = dict(same_shape=same, max_pixel_difference=int(np.abs(a - b).max()) if same else None,
                         frozen_png_sha256=hashlib.sha256((V3 / f"{name}.png").read_bytes()).hexdigest())
    return figs, pix


def layout(fig):
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    W, Hh = fig.canvas.get_width_height()
    T = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(rd)
            if bb.width > 0 and bb.height > 0:
                T.append((t.get_text().replace("\n", " / "), t.get_fontsize(), bb))
    # tick labels outside the axis range are not drawn
    vis = []
    hidden = set()
    for ax in fig.axes:
        for axis, lim, i in ((ax.xaxis, ax.get_xlim(), 0), (ax.yaxis, ax.get_ylim(), 1)):
            lo, hi = sorted(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 * abs(hi - lo) <= tk.get_loc() <= hi + 1e-9 * abs(hi - lo)):
                    hidden |= {id(tk.label1), id(tk.label2)}
                for lb, on in ((tk.label1, tk.label1.get_visible()), (tk.label2, tk.label2.get_visible())):
                    if not on:
                        hidden.add(id(lb))
    for t in fig.findobj(Text):
        if id(t) not in hidden and t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(rd)
            if bb.width > 0:
                vis.append((t.get_text().replace("\n", " / "), t.get_fontsize(), bb))
    off = [v[0] for v in vis if v[2].x0 < -0.5 or v[2].y0 < -0.5 or v[2].x1 > W + 0.5 or v[2].y1 > Hh + 0.5]
    ov = []
    for i in range(len(vis)):
        for j in range(i + 1, len(vis)):
            a, b = vis[i][2], vis[j][2]
            w, h = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1.0 and h > 2.5:
                ov.append((vis[i][0], vis[j][0]))
    return dict(width_in=round(float(fig.get_figwidth()), 3), min_font_pt=round(min(v[1] for v in vis), 2), text_outside_canvas=off, text_overlaps=ov)


def main():
    D = N.load()
    with tempfile.TemporaryDirectory() as tmp:
        old, pix = frozen_figures(tmp)
        new, lay = {}, {}
        for name in N.FIGS:
            new[name] = N.build(D, name)
            lay[name] = layout(new[name][0])
        rep = dict(tolerance=TOL, frozen_render=pix, layout=lay, panels=[])
        good = all(p["max_pixel_difference"] == 0 for p in pix.values())
        for f0, i, f1, k in MAP:
            ax0, ax1 = old[f0].axes[i], new[f1][1][k]
            e0, e1 = elements(ax0), elements(ax1)
            r, ok = compare(e0, e1)
            o0, o1 = outside(ax0, e0), outside(ax1, e1)
            good &= ok and o1 <= o0
            rep["panels"].append(dict(v3=f"{f0}[{i}]", new=f"{f1}({k})", ok=ok, elements=r, vertices_outside_axes=dict(v3=o0, new=o1)))
    good &= all(v["min_font_pt"] >= 7.5 and not v["text_outside_canvas"] and not v["text_overlaps"] for v in lay.values())
    rep["ok"] = bool(good)
    n = sum(e["matched"] for p in rep["panels"] for e in p["elements"].values())
    rep["n_elements_matched"] = n
    (HERE / "consistency_check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    L = ["# Consistency check: paper/figs against the frozen v3 figures", "",
         f"Produced by `paper/figs/check_figs.py`. Overall: **{'PASS' if good else 'FAIL'}**; {n} data elements compared one by one, tolerance {TOL:g}.", "",
         "## Frozen v3 code re-run in memory vs frozen PNG files", "", "| figure | same size | largest pixel difference |", "|---|---|---|"]
    L += [f"| {k} | {v['same_shape']} | {v['max_pixel_difference']} |" for k, v in pix.items()]
    L += ["", "## Data elements per panel", "", "| v3 panel | new panel | elements v3 / new / matched | largest difference | result |", "|---|---|---|---|---|"]
    for p in rep["panels"]:
        e = p["elements"].values()
        L.append(f"| {p['v3']} | {p['new']} | {sum(x['v3'] for x in e)} / {sum(x['new'] for x in e)} / {sum(x['matched'] for x in e)} | "
                 f"{max([x['max_abs_diff'] for x in e] or [0]):.1e} | {'ok' if p['ok'] else 'DIFFERENT'} |")
    L += ["", "The v3 table panel fig2 (d) is Table II of the paper; its colour bar is axes 2 and its legend axes 3 of that figure.", "",
          "## Layout of the new figures", "", "| figure | width [in] | smallest type [pt] | text outside canvas | overlapping text |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['width_in']} | {v['min_font_pt']} | {len(v['text_outside_canvas'])} | {len(v['text_overlaps'])} |" for k, v in lay.items()]
    L += ["", "Type sizes are nominal sizes at print width; subscripts and superscripts are typeset smaller, as in the text."]
    (HERE / "consistency_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("PASS" if good else "FAIL", n, "elements")
    for p in rep["panels"]:
        if not p["ok"] or p["vertices_outside_axes"]["new"] > p["vertices_outside_axes"]["v3"]:
            print(p["v3"], p["new"], {k: v for k, v in p["elements"].items() if not v["ok"]}, p["vertices_outside_axes"])
    for k, v in pix.items():
        print(k, v["max_pixel_difference"])
    for k, v in lay.items():
        print(k, v["min_font_pt"], v["text_outside_canvas"], v["text_overlaps"][:6])
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
