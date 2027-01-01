"""Correct the equal-width sideband yield in the inner-radius probe."""
import math
from rev2_common import R1, OUT, read, save


def main():
    src = read(R1 / "pkg3d.json")
    for row in src["bins"].values():
        count = int(2 * row["n_sideband_est_bkg"])
        assert math.isclose(row["s_over_b"], row["n_window"] / row["n_sideband_est_bkg"] - 1)
        assert count == 2 * row["n_sideband_est_bkg"]
        signal = row["n_window"] - count
        row.update(n_sideband=count, n_sideband_est_bkg=count, sig_est=signal, s_over_b=signal/count)
    src["method"] = "Symmetric 50 MeV signal window and 50 MeV total sideband width. Frozen peak fit width preserved."
    save(OUT / "rev2_inner_radius.json", src)


if __name__ == "__main__":
    main()
