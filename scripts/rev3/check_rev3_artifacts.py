"""Check Revision 3 quantitative artifacts against their local sources."""
import re
import subprocess

from gen_rev3_numbers import SOURCES, SUMMARY, TEX, MAP, REPORT, entries, render, report
from rev3_common import OUT, ROOT, read

DEF = re.compile(r"\\defV\{([^}]+)\}\{(.+)\}")


def main():
    summary=read(SUMMARY)
    assert summary["packages"]=={k:read(OUT/f) for k,f in SOURCES.items()}
    macros=entries(summary)
    older=set()
    for name in ("numbers.tex","numbers_rev1.tex","numbers_rev2.tex","numbers_rev2_fmt.tex"):
        older.update(re.findall(r"(?m)^\\defV\{([^}]+)\}",(TEX.parent/name).read_text(encoding="utf-8")))
    seen=set()
    for line in TEX.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("%"):
            continue
        match=DEF.fullmatch(line)
        assert match,line
        key,value=match.groups()
        assert key.startswith("rev3.") and key not in older and key not in seen,key
        assert value==macros[key].rendering(),key
        seen.add(key)
    assert seen==macros.keys()
    tex,mapping=render(macros)
    assert tex==TEX.read_text(encoding="utf-8") and mapping==MAP.read_text(encoding="utf-8")
    assert report(summary)==REPORT.read_text(encoding="utf-8")
    d=summary["packages"]
    assert d["density"]["Z_center_legacy"]["n_surviving"]==0
    assert d["toys"]["max_bdt_full_vs_subset_abs"]<1e-12 and d["toys"]["n_recomputed"]==102
    assert d["toys"]["n_centers_changed"]==0
    r=d["rho"]["rho0_regression"]
    assert r["M2_sd"]>.01 and r["max_parameter_diff"]<1e-9 and abs(r["chi2"]-76.907848)<1e-6
    assert d["highpt"]["n_bootstrap"]==len(d["highpt"]["bootstrap_draws"])==50
    print(f"PASS {len(seen)} numeric macros, source map, and Revision 3 package invariants",flush=True)
    subprocess.run([r"C:\Program Files\PyManager\python.exe","-B",str(ROOT/"scripts/stage2c/make_freeze_manifest.py"),"--check"],
                   cwd=ROOT,check=True)


if __name__=="__main__":
    main()
