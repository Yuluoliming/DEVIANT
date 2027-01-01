"""Validate Revision 2 numbers, figures, tests and frozen records."""
import argparse
import re
import subprocess
import sys

from rev2_common import ROOT, OUT, read
from gen_rev2_numbers import FILES, SUMMARY, TEX, MAP, entries, render
from make_rev2_figs import PRD, ML, PRD_STEMS, ML_STEMS
from check_rev1_artifacts import pdf_fonts, require

sys.path.insert(0,str(ROOT/"paper"))
from verify_paper import BLACK

MACRO = re.compile(r"\\defV\{([A-Za-z0-9_.]+)\}\{(-?\d+(?:\.\d+)?)\}")


def macros():
    summary=read(SUMMARY)
    require(summary["packages"]=={k:read(OUT/p) for k,p in FILES.items()},"Stale consolidation")
    expected={r.key:r for r in entries(summary)}
    old=set()
    for name in ("numbers.tex","numbers_rev1.tex"):
        old.update(re.findall(r"(?m)^\\defV\{([^}]+)\}",(TEX.parent/name).read_text(encoding="utf-8")))
    disk=TEX.read_text(encoding="utf-8")
    observed={}
    for line in disk.splitlines():
        if not line or line.startswith("%"):
            continue
        m=MACRO.fullmatch(line)
        require(m,f"Invalid numeric macro: {line}")
        key,val=m.groups()
        require(key not in old and key not in observed and key in expected,f"Unexpected or duplicate macro {key}")
        row=expected[key]
        require(abs(float(val)-row.value)<=(.5+1e-9)*10**-row.digits,f"Numeric mismatch for {key}")
        observed[key]=val
    require(observed.keys()==expected.keys(),"Incomplete macro catalogue")
    tex,md=render(expected.values())
    require(disk==tex and MAP.read_text(encoding="utf-8")==md,"Edited macro or source map")
    print(f"PASS {len(observed)} numeric macros checked against revision summary and package files",flush=True)


def figures():
    from PIL import Image
    for directory,names,width in ((PRD,PRD_STEMS,7.),(ML,ML_STEMS,5.5)):
        for stem in names:
            pdf=directory/(stem+".pdf")
            fonts,pt=pdf_fonts(pdf,width)
            proc=subprocess.run(["pdftotext",str(pdf),"-"],check=True,capture_output=True)
            err_lines=[ln for ln in proc.stderr.decode("utf-8","replace").splitlines() if ln.strip() and not re.match(r"^pdftotext:\s*(?:security risk:|major issue:)",ln)]
            require(not err_lines,f"{stem}: pdftotext reported {err_lines!r}")
            normalized=" ".join(proc.stdout.decode("utf-8").split())
            for pattern,_ in BLACK:
                if pattern==r"1\.02\b":
                    pattern=r"slope[^.]{0,80}\b1\.02\b"
                require(not re.search(pattern,normalized,re.I),f"{stem}: banned wording matched {pattern}")
            with Image.open(pdf.with_suffix(".png")) as png:
                require(png.format=="PNG" and abs(png.width/300-width)<.01,f"{stem}: PNG width/format")
                require(all(abs(n-300)<.1 for n in png.info.get("dpi",(0,0))),f"{stem}: non-300 dpi")
                png.verify()
            print(f"PASS {stem}: {fonts} embedded TrueType fonts, minimum {pt:.2f} pt, clean text and 300 dpi PNG",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only",action="store_true")
    args=parser.parse_args()
    if not args.figures_only:
        macros()
    figures()
    if not args.figures_only:
        subprocess.run([sys.executable,"-m","pytest",str(ROOT/"tests/test_rev1.py"),"-v"],cwd=ROOT,check=True)
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/stage2c/make_freeze_manifest.py"),"--check"],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
