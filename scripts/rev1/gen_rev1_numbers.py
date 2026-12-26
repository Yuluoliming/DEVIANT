r"""Generate the additive Revision 1 \V keys and their source map."""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "rev1"
SUMMARY = OUT / "rev1_compute_summary.json"
DIAG = OUT / "pkg3a_z_gap2_diag.json"
TEX = ROOT / "paper" / "numbers_rev1.tex"
MAP = OUT / "rev1_macro_map.md"
TAGS = ("lgbm_joint", "part_joint")
SWITCHES = ("TT", "TF", "FT", "FF", "B_strict", "R5_only")
REGIONS = ("R1u", "R1", "R2", "R3", "R4", "R5")
BASES = ("1.0", "0.95", "0.9", "0.85")
ALIASES = dict(lgbm_joint="bdt", part_joint="part", lgbm_joint_B="bdt", part_joint_B="part",
               r5_share_all_pct="track_share_pct", r5_share_matched_pct="matched_share_pct")
LABELS = {
    "track_share_pct": "Track share",
    "c_flip_pct": "Absolute decision-flip share",
    "c_flip_boot_sd_pct": "Event-bootstrap SD of absolute decision-flip share",
    "c_pos_pct": "Pass-to-fail share of absolute flip weight",
    "c_neg_pct": "Fail-to-pass share of absolute flip weight",
    "first_order_resp_pct": "Region contribution to the net first-order loss coefficient",
    "first_order_resp_boot_sd_pct": "Event-bootstrap SD of the first-order loss coefficient",
    "diff_pct": "First-order minus exact re-scoring [pp]",
    "total_pct": "First-order efficiency shift at zero pre-drop",
    "central": "Relative signal-efficiency shift",
    "total_up": "Upper total uncertainty",
    "total_down": "Lower total uncertainty magnitude",
    "boot_sd": "Bootstrap standard deviation",
    "eps_B_mean": "Background efficiency mean across seeds",
    "eps_B_sd": "Background efficiency seed SD",
    "trk_frac_unw": "Unweighted share of tracks clipped at unit survival",
    "trk_frac_w": "Weighted share of tracks clipped at unit survival",
    "flip_wt_lgbm": "BDT decision-flip weight carried by clipped tracks",
    "flip_wt_part": "ParT decision-flip weight carried by clipped tracks",
    "frac_above_1": "Unweighted share of tracks with scale factor above unity",
    "eps_S": "Signal efficiency",
    "eps_S_vertex": "Signal efficiency of explicit vertex selection",
    "loss_pct": "Relative efficiency loss under 1% track removal",
    "loss_salt_se": "Loss standard error across salts",
    "loss_ev_boot_sd": "Loss event-bootstrap SD",
    "pass_to_fail_pct": "Pass-to-fail contribution",
    "fail_to_pass_pct": "Fail-to-pass contribution",
    "vtx_over_tag_tot_sd": "Total SD of vertex-to-tagger loss ratio",
    "nu_eff_rms_formula": "Corrected effective degrees of freedom for pull RMS",
    "mvn_sim_band_68": "Central 68% unit-pull RMS interval from multivariate normal draws",
    "mvn_sim_band_95": "Central 95% unit-pull RMS interval from multivariate normal draws",
    "p_mvn_upper_tail": "Multivariate normal upper-tail probability for observed RMS",
    "rms_rel_resid": "RMS of relative yield residuals",
    "rel_resid": "Observed minus predicted yield divided by predicted yield",
    "peak_in_lam_frac": "Signal peak share in the Lambda window",
    "delta_m40_A_lgbm": "Signed m40 BDT switch-A efficiency change in the null stress test [pp]",
    "delta_m40_A_part": "Signed m40 ParT switch-A efficiency change in the null stress test [pp]",
    "delta_m40_B_lgbm": "Signed m40 BDT switch-B efficiency change in the null stress test [pp]",
    "s_over_b": "Signal-to-background yield ratio",
    "sigma_eff_MeV": "Effective signal mass width [MeV]",
}


def lookup(document, path):
    for part in path:
        document = document[part]
    return document


def slug(part):
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(ALIASES.get(part, part)).replace(".", "p")).strip("_")


def json_path(path):
    return "$" + "".join(f"[{json.dumps(p)}]" for p in path)


@dataclass(frozen=True)
class Number:
    key: str
    source: Path
    paths: tuple
    meaning: str
    digits: int | str
    scale: int
    operation: str

    def value(self, data):
        values = [lookup(data[self.source], path) for path in self.paths]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
            raise ValueError(f"{self.key} requires finite numeric values")
        match self.operation:
            case "identity":
                value, = values
            case "sum":
                value = sum(values)
            case "difference":
                value = values[0] - values[1]
            case "ratio":
                value = values[0] / values[1]
            case "max_abs":
                value = max(map(abs, values))
            case _:
                raise ValueError(self.operation)
        return value * self.scale

    def render(self, data):
        value = self.value(data)
        if not math.isfinite(value):
            raise ValueError(f"{self.key} is not finite after conversion")
        if self.digits == "sci" and value:
            mantissa, exponent = f"{value:.2e}".split("e")
            exponent = int(exponent)
            return rf"\ensuremath{{{mantissa}\times 10^{{{exponent}}}}}", f"{mantissa} × 10^{exponent}"
        if self.digits == "sci":
            return "0", "0"
        if self.digits == 0:
            formatted = f"{value:,.0f}" if abs(value) >= 10000 else f"{value:.0f}"
            return formatted.replace(",", r"\,"), formatted
        if round(value, self.digits) == 0:
            value = 0
        formatted = f"{value:.{self.digits}f}"
        return formatted, formatted


class Catalog:
    def __init__(self, data):
        self.data = data
        self.numbers = {}

    def add(self, key, path, meaning, *, digits=None, scale=1, source=SUMMARY,
            operation="identity", paths=None):
        key = "rev1." + key
        if key in self.numbers:
            raise ValueError(f"Duplicate key {key}")
        if digits is None:
            v = lookup(self.data[source], path)
            digits = 0 if type(v) is int else 2
        self.numbers[key] = Number(key, source, paths or (path,), meaning, digits, scale, operation)

    def fields(self, key, path, context, fields, **formatting):
        for field in fields:
            label = LABELS.get(field, field.replace("_", " "))
            self.add(f"{key}.{slug(field)}", (*path, field), f"{context} · {label}", **formatting)

    def tree(self, key, path, context, style, *, source=SUMMARY, dimensions=(),
             exclude=()):
        value = lookup(self.data[source], path)
        if isinstance(value, (dict, list)):
            entries = value.items() if isinstance(value, dict) else enumerate(value)
            for child, _ in entries:
                if child in exclude:
                    continue
                alias = dimensions[child] if isinstance(child, int) and dimensions else slug(child)
                label = LABELS.get(child, str(ALIASES.get(child, child)).replace("_", " "))
                self.tree(f"{key}.{alias}", (*path, child), f"{context} · {label}", style,
                          source=source, exclude=exclude)
        elif type(value) in (int, float):
            digits, scale = style(path, value)
            self.add(key, path, context, digits=digits, scale=scale, source=source)


def default_style(path, value):
    return (0 if type(value) is int else 2), 1


def coverage(c):
    root = ("packages", "pkg1a_flips", "masses")
    all_deviations = []
    fields = ("track_share_pct", "c_flip_pct", "c_flip_boot_sd_pct", "c_pos_pct",
              "c_neg_pct", "first_order_resp_pct", "first_order_resp_boot_sd_pct")
    for mass in ("40", "15"):
        m, key = (*root, mass), f"p1a.m{mass}"
        context = f"m{mass} zero pre-drop"
        for view in ("all", "ct10", "ct100", "all_eq"):
            for tag in TAGS:
                p = (*m, "views", view, tag)
                k, label = f"{key}.{view}.{slug(tag)}", f"{context} · {view} · {slug(tag)}"
                for region in REGIONS:
                    c.fields(f"{k}.{region}", (*p, "regions", region), f"{label} · {region}", fields)
                for field in ("track_share_pct", "c_flip_pct", "first_order_resp_pct", "c_pos_pct", "c_neg_pct"):
                    c.add(f"{k}.R1plusR1u.{field}", p, f"{label} · R1+R1u · {LABELS[field]}",
                          digits=2, operation="sum",
                          paths=tuple((*p, "regions", r, field) for r in ("R1", "R1u")))
                if view == "all":
                    for subset in lookup(c.data[SUMMARY], (*p, "subsets")):
                        c.fields(f"{k}.{subset}", (*p, "subsets", subset), f"{label} · {subset}", fields)
        validation = (*m, "validation_vs_exact")
        c.tree(f"{key}.validation", validation, f"{context} · validation against exact re-scoring",
               lambda p, v: (3, 1))
        paths = [(*validation, trial, tag, "diff_pct")
                 for trial in lookup(c.data[SUMMARY], validation) for tag in TAGS]
        all_deviations.extend(paths)
        c.add(f"{key}.validation.max_abs_diff_pp", validation, f"{context} · Maximum absolute discrepancy [pp]",
              digits=3, operation="max_abs", paths=tuple(paths))
        for section, name in (("occupancy_robustness", "grid"), ("ks_boot_r5_uncertainty", "ks_boot")):
            c.tree(f"{key}.{name}", (*m, section), f"{context} · R5 3D occupancy · {name}", default_style)
        c.tree(f"{key}.delta_r1", (*m, "delta_r1_zero_predrop"), f"{context} · first-order shift [%]", default_style)
    c.add("p1a.validation.max_abs_diff_pp", root, "Maximum absolute exact versus first-order discrepancy, both masses [pp]",
          digits=3, operation="max_abs", paths=tuple(all_deviations))


def propagation(c):
    root = ("packages", "pkg1bc_switches_predrop")
    fraction = lambda p, v: (2, 100)
    for base in BASES:
        c.fields(f"p1bc.eps_b.base{slug(base)}.bdt", (*root, "bg_eps_B_scan", base, "lgbm_joint"),
                 f"Fixed thresholds · base {base} · BDT [%]", ("eps_B_mean", "eps_B_sd"),
                 digits=4, scale=100)
        c.fields(f"p1bc.eps_b.base{slug(base)}.part", (*root, "bg_eps_B_scan", base, "part_joint"),
                 f"Fixed thresholds · base {base} · ParT [%]", ("eps_B_mean", "eps_B_sd"),
                 digits=4, scale=100)
    for mass in ("40", "15"):
        m, key = (*root, "masses", mass), f"p1bc.m{mass}"
        for block, name in (("switches_085", "switch"), ("low_pt_085", "low_pt")):
            for mode in lookup(c.data[SUMMARY], (*m, block)):
                c.tree(f"{key}.{name}.{mode}", (*m, block, mode, "totals"),
                       f"m{mass} · base 0.85 · {mode} [%]", fraction)
        pairs = (*m, "paired_diffs_085")
        for pair, views in lookup(c.data[SUMMARY], pairs).items():
            for view, tags in views.items():
                for tag in tags:
                    p, k = (*pairs, pair, view, tag), f"{key}.paired.{pair}.{view}.{slug(tag)}"
                    label = f"m{mass} · base 0.85 · paired shift {pair} · {view} · {slug(tag)} [pp]"
                    c.fields(k, p, label, ("central", "boot_sd"), digits=2, scale=100)
                    for i, q in enumerate(("q16", "q50", "q84")):
                        c.add(f"{k}.{q}", (*p, "boot_q16_50_84", i), f"{label} · bootstrap {q}", digits=2, scale=100)
        for base in BASES:
            p, k = (*m, "predrop_scan", base), f"{key}.base{slug(base)}"
            label = f"m{mass} · base {base}"
            c.tree(f"{k}.eps_s", (*p, "eps_S_ref"), f"{label} · signal efficiency [%]", fraction)
            c.tree(f"{k}.loss_1pct", (*p, "loss_1pct_indep"), f"{label} · signed 1% loss [%]",
                   lambda p, v: (3, 1))
            c.tree(f"{k}.clipped", (*p, "budget_TT_clipping"), f"{label} · clipping at unit survival [%]", fraction)
            if base == "1.0":
                c.fields(k, p, f"{label} [%]", ("frac_above_1",), digits=2, scale=100)
            else:
                for tag in TAGS:
                    mean = ("loss_1pct_indep", tag, "mean")
                    c.add(f"{k}.{slug(tag)}.amplification", (*p, *mean),
                          f"{label} · {slug(tag)} · sensitivity relative to base 1",
                          digits=3, operation="ratio", paths=((*p, *mean), (*m, "predrop_scan", "1.0", *mean)))


def equal_efficiency(c):
    root = ("packages", "pkg1d_equal_es_curves", "masses")

    def style(path, value):
        if path[-1] in ("eps_S", "eps_S_vertex"):
            return 2, 100
        if path[-1] == "eps_B":
            return "sci", 1
        return 2, 1

    for mass in ("40", "15"):
        m, key = (*root, mass), f"p1d.m{mass}"
        c.add(f"{key}.eps_s_vertex", (*m, "eps_S_vertex"), f"m{mass} · vertex signal efficiency [%]", digits=2, scale=100)
        for rho in ("0.0", "1.0"):
            p, k = (*m, "by_rho", rho), f"{key}.rho{int(float(rho))}"
            label = f"m{mass} · rho={rho}"
            c.tree(f"{k}.vertex", (*p, "vertex"), f"{label} · explicit vertex", style)
            for point, values in lookup(c.data[SUMMARY], (*p, "fixed_eps_S")).items():
                percent = round(100 * float(point))
                if values["is_vertex_wp"] or percent in (10, 15, 30, 50, 70):
                    wp = "vtx" if values["is_vertex_wp"] else f"es{percent}"
                    c.tree(f"{k}.{wp}", (*p, "fixed_eps_S", point), f"{label} · signal WP {wp}", style)


def diagnostics(c):
    root = ("packages", "pkg2_diagnostics")
    p = (*root, "sec_2a_table4_neff")
    for task, entries in lookup(c.data[SUMMARY], (*p, "classes")).items():
        for model in entries:
            row, k = (*p, "classes", task, model), f"p2.table4.{task}.{model}"
            label = f"Table IV · {task} · {model}"
            c.fields(k, row, label, ("n_total", "n_corr_valid", "nu_eff_rms_formula", "obs_rms"))
            c.fields(k, row, label, ("p_mvn_upper_tail",), digits="sci")
            for level in (68, 95):
                for i, edge in enumerate(("lo", "hi")):
                    field = f"mvn_sim_band_{level}"
                    c.add(f"{k}.mvn{level}.{edge}", (*row, field, i), f"{label} · {LABELS[field]} · {edge}")
    p = (*p, "pt_const_indep_N")
    residual_style = lambda path, v: (1, 100) if "rel_resid" in str(path[-1]) else default_style(path, v)
    c.tree("p2.pt.summary", (*p, "summary"), "pT holdout · summary · relative residuals [%]", residual_style)
    for i, task in enumerate(lookup(c.data[SUMMARY], (*p, "tasks"))):
        c.tree(f"p2.pt.t{task['task']}", (*p, "tasks", i), f"pT holdout · task {task['task']}", residual_style)
    c.tree("p2.chi2", (*root, "sec_2b_chi2_242_hartlap"), "Unity hypothesis · covariance audit",
           lambda path, v: ("sci", 1) if path[-1].startswith("p_") else default_style(path, v),
           exclude=("convergence_by_nrep",))
    p = (*root, "sec_2c_kinematics_and_migration")
    probes = (*p, "sig_bins_z_gt_2p5")
    i, = (i for i, row in enumerate(lookup(c.data[SUMMARY], probes)) if row["name"] == "s[1,6,1]")
    c.tree("p2.probe.g1d6e1", (*probes, i), "Probe kinematics in s[1,6,1]", default_style)
    for i, row in enumerate(lookup(c.data[SUMMARY], (*p, "high_pt_alpha_scan"))):
        c.tree(f"p2.alpha.step{i}", (*p, "high_pt_alpha_scan", i), f"High-pT alpha scan · alpha={row['alpha_above_4gev']}",
               lambda path, v: (0 if type(v) is int else 4, 1))
    for mass in ("40", "15"):
        p_mass = (*p, "r_migration", f"sig_m{mass}")
        c.tree(f"p2.r_migration.m{mass}.diag_pct", (*p_mass, "diag_retention"),
               f"m{mass} · radius migration diagonal retention [%]", lambda p, v: (1, 100))
    p = (*root, "sec_2d_rho_and_density")
    c.tree("p2.rho.formula", (*p, "rho_formula_example_s08"), "Pair survival at s=0.8 · exact a=0.85 versus a=1",
           lambda p, v: (4, 1))
    c.tree("p2.rho.grid", (*p, "rho1_cell_grid_robustness"), "m40 · rho=1 grid robustness", default_style)
    c.tree("p2.density.migration", (*p, "density_migration"), "Density migration after random removal [%]",
           lambda p, v: (1, 100))
    c.tree("p2.density.corr", (*p, "density_exogenous_corr"), "Density correlations and high-density population",
           lambda p, v: (2, 100) if p[-1].startswith("frac_") else (3, 1))


def controls(c):
    root = ("packages", "pkg3_calibration_checks")
    p = (*root, "sec_3a_z_nonz_nlo")
    for sample in ("Z_only", "nonZ_only", "main_all_frozen", "diff_Z_minus_nonZ", "z_lo_vs_nlo_shape"):
        def style(path, value):
            if "downstream" in ".".join(map(str, path)) or str(path[-1]).startswith("m40_"):
                return 2, 100
            if "nlo_over_lo_rel_to_g1" in path or "gap_means" in path:
                return 3, 1
            return (4, 1) if str(path[-1]).startswith("beta") else default_style(path, value)

        c.tree(f"p3a.{sample}", (*p, sample), f"Z control · {sample}", style, exclude=("seconds",))
    diff = (*p, "diff_Z_minus_nonZ")
    for switch in ("A", "B"):
        for tag in ("lgbm", "part"):
            field = f"m40_{switch}_{tag}"
            c.add(f"p3a.diff_Z_minus_nonZ.{field}_sigma", diff, f"Z minus non-Z · {field} signed significance",
                  digits=2, operation="ratio", paths=((*diff, field), (*diff, f"{field}_sd")))
    p = (*root, "sec_3b_null_confounders")
    baseline = (*p, "null_baseline", "beta1")
    for scenario in lookup(c.data[SUMMARY], p):
        row, k = (*p, scenario), f"p3b.{scenario}"
        if scenario == "lambda_window_overlap_diagnostic":
            c.tree(k, row, "Lambda-window overlap · z-asymmetry bin", lambda path, v: (1, 100)
                   if str(path[-1]).endswith("_frac") else default_style(path, v))
            continue
        context = ("True non-V0 Lambda background" if "nonv0" in scenario else
                   "Lambda-window mass-shoulder step artifact" if "bg_mass" in scenario else "Null confounder")
        c.fields(k, row, f"{context} · {scenario}", ("beta1", "beta1_err"), digits=4)
        c.add(f"{k}.delta_beta1", row, f"{context} · {scenario} · beta1 minus null baseline",
              digits=4, operation="difference", paths=((*row, "beta1"), baseline))
        c.fields(k, row, f"{context} · {scenario}", ("delta_m40_A_lgbm", "delta_m40_A_part", "delta_m40_B_lgbm"),
                 digits=2, scale=100)
    p = (*root, "sec_3c_sideband_alt_mass_2d")
    c.fields("p3c", p, "Low-sideband kinematic bound [MeV]", ("analytic_m_pipi_min_MeV", "low_sideband_upper_edge_MeV"))
    c.tree("p3c.kinematics", (*p, "kinematic_check"), "Observed masses for z ≥ 0.9", default_style)
    matrix = (*p, "matrix_2d_yield_x_psat")
    for psat in lookup(c.data[SUMMARY], matrix):
        def style(path, value):
            field = path[-1]
            if field.startswith("m40_"):
                return 2, 100
            if field == "p":
                return "sci", 1
            return (4, 1) if field.startswith("beta") else default_style(path, value)

        c.tree(f"p3c.matrix.ps{psat}", (*matrix, psat), f"Yield model × p_sat={psat} GeV · downstream shifts [%]", style)
    c.tree("p3d.radius", (*root, "sec_3d_inner_radius_probe", "bins"),
           "Inner-radius data mass peak by radius bin [cm]", default_style)


def control_diagnostic(c):
    def style(path, v):
        return (0 if type(v) is int else 3), 1

    for sample in ("Z_only", "nonZ_only"):
        p = ("fits", sample)
        c.tree(f"diag.{sample}.fit", p, f"{sample} · central fit",
               style, exclude=("gap2_parameters", "pinned"), source=DIAG)
        c.tree(f"diag.{sample}.switch_b", ("switch_b_m40", sample), f"{sample} · m40 switch B ablation [%]",
               lambda p, v: (2, 100), source=DIAG)
    c.tree("diag.common_gap2", ("common_gap2",), "Same-bin gap-2 means under common weights", style, source=DIAG)
    c.add("diag.gap2_mean_difference_sigma", ("gap2_mean_difference_sigma",),
          "Signed gap-2 mean shift in units of combined Laplace error", digits=2, source=DIAG)
    for name in ("raw", "raw_gap1_inclusive"):
        c.tree(f"diag.yield.{name}", ("z_yield_crosscheck", name), f"Z-only · {name} Data/MC yield ratio",
               style, source=DIAG)
    for name in ("n_pv", "ks_pt", "joint"):
        p = ("z_yield_crosscheck", "spectrum_checks", name, "standardized")
        c.tree(f"diag.yield.{name}", p, f"Z-only · Data/MC standardized on {name}", style,
               exclude=("weights",), source=DIAG)


def catalog():
    docs = {p: json.loads(p.read_text(encoding="utf-8")) for p in (SUMMARY, DIAG)}
    c = Catalog(docs)
    for collect in (coverage, propagation, equal_efficiency, diagnostics, controls, control_diagnostic):
        collect(c)
    return c


def render(c):
    header = [
        "% Generated by scripts/rev1/gen_rev1_numbers.py. Do not edit by hand.",
        r"% Load after numbers.tex. Use \V{rev1.<key>} and supply units in the manuscript.",
    ]
    md = [
        "# Revision 1 number macros", "",
        r"Load numbers_rev1.tex after numbers.tex with \input{numbers_rev1} and use \V{key}.",
        "Percent macros evaluate to numbers in percent units. Supply the percent sign in LaTeX.",
        "Each JSONPath identifies the input to the listed conversion. Array indices are zero-based.", "",
    ]
    sections = {
        "p1a": "Package 1A · flip coverage and first-order propagation",
        "p1bc": "Packages 1B and 1C · switches and pre-drop",
        "p1d": "Package 1D · equal signal efficiency",
        "p2": "Package 2 · calibration statistics and kinematics",
        "p3a": "Package 3A · Z control sample",
        "p3b": "Package 3B · null confounders",
        "p3c": "Package 3C · yield models",
        "p3d": "Package 3D · inner-radius data",
        "diag": "Package 3A · gap-2 diagnosis",
    }
    last = None
    code = chr(96)
    for entry in c.numbers.values():
        section = entry.key.split(".")[1]
        if section != last:
            md.extend(("", f"## {sections[section]}", "",
                       "| Macro key | Rendered value | Source JSON path | Meaning |",
                       "|---|---:|---|---|"))
            last = section
        tex, display = entry.render(c.data)
        header.append(rf"\defV{{{entry.key}}}{{{tex}}}")
        paths = " + " if entry.operation == "sum" else "<br>"
        source = paths.join(f"{code}{entry.source.name} {json_path(p)}{code}" for p in entry.paths)
        conversion = []
        if entry.operation != "identity":
            conversion.append(entry.operation.replace("_", " "))
        if entry.scale != 1:
            conversion.append(f"× {entry.scale}")
        if conversion:
            source += "<br>" + ", ".join(conversion)
        md.append(f"| {code}{entry.key}{code} | {display} | {source} | {entry.meaning.replace('|', '&#124;')} |")
    return "\n".join(header) + "\n", "\n".join(md) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    c = catalog()
    for path, content in zip((TEX, MAP), render(c)):
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale artifact: {path}")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"{'Verified' if args.check else 'Generated'} {len(c.numbers)} Revision 1 numeric macros and source-map entries")


if __name__ == "__main__":
    main()
