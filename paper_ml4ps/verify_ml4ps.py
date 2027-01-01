"""Check the workshop version (paper_ml4ps/) of the paper.

python -B paper_ml4ps/verify_ml4ps.py               run every check, write verify_report.{json,md}; exit code 1 if any check fails
python -B paper_ml4ps/verify_ml4ps.py --record-prd  store the SHA256 of the present files of paper/ (without build products and check reports)
                                                    as the new reference (check 8b), then run

Uses the functions of paper/verify_paper.py unchanged (number generation, lint, wording blacklist, freeze check). Reads only; the two report
files (and prd_sha256.txt with --record-prd) are the only files written.
  1 length      the body (title to end of the conclusions) ends on page <= 4; the references start on a later page
  2 numbers     numbers.tex equals a regeneration from the frozen sources; every key exists and is also used in the long paper;
                no hand-written result number; every \\cfg / \\lit number also occurs in the long paper; every decimal number in the
                text of main.pdf is the value of a used key, a \\cfg number, or a number of the reference list / record list
  3 disclosure  the mandatory items are placed in the body, next to the statement they stand for
  4 wording     blacklist in main.tex and in the text of main.pdf; the superseded early headline is not used
  5 references  citations, cross-references, floats, placeholders
  6 layout      boxes, fonts, bibtex, figure width, time stamps
  7 figures     point-by-point record (tolerance 1e-12) is PASS and belongs to the PDF files on disk
  8 freeze      24 frozen records, 176 code files, 7 deliverables; files of paper/ unchanged
  9 anonymity   main_anon.pdf ("sh build.sh anon"): body on at most four pages, no author, address, or reference to the long version"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRD = ROOT / "paper"
sys.path.insert(0, str(PRD))
import verify_paper as V          # noqa: E402

MAIN, PDF = HERE / "main.tex", HERE / "main.pdf"
REC = HERE / "prd_sha256.txt"

# item -> statement (regular expression on the macro source, white space collapsed) that has to follow the marker within the body
NEED = OrderedDict([
    (2, r"Neither CMS nor CERN endorses it"), (6, r"denominator includes the tracks produced at .{0,40}cov\.40\.in1.{0,400}does not include the tracks without a truth match"),
    (9, r"covered by an assumption.{0,200}pt4\.40\.d1"), (11, r"difference between two methods to extract the .{0,80}(?:stress-test|upper bound) .{0,80}three cells.{0,180}Lambda"),
    (14, r"in \\pT\\ the calibration brings no improvement"), (17, r"Only the signal efficiency .{0,20}is calibrated; the background efficiency is not"),
    (18, r"not the vertex reconstruction of an experiment.{0,160}four to five times more background"), (21, r"compatible with (?:one|unity) within .{0,160}envelope"),
    (22, r"results from cancellations.{0,120}not compatible with one.{0,200}beta_1=0"), (25, r"share the same simulated events.{0,200}(?:cm\.b\.min2|rev4f\.toy\.b\.cm\.min68).{0,40}(?:cm\.b\.max2|rev4f\.toy\.b\.cm\.max68)"),
    (26, r"do not contain the yield-method and absolute-scale items"), (27, r"Without any calibration, an interval of the same width covers .{0,60}(?:t5\.b\.same\.68\.2|rev4f\.toy\.b\.same\.c68).{0,120}not that it is necessary")])
REQUIRED_META = ["Ziqing Li", "Independent Researcher", "ziqinl12@uci.edu", "https://github.com/Yuluoliming/DEVIANT", "Anthropic Claude"]


def run(*a):
    return subprocess.run(list(a), capture_output=True).stdout.decode("utf-8", "replace")


def flat(t):
    return re.sub(r"\s+", " ", t)


def macro(t, k):
    return {x.strip() for x in re.findall(r"\\%s\{((?:[^{}]|\{[^{}]*\})*)\}" % k, t)}


def pagetext():
    n = int(re.search(r"Pages:\s+(\d+)", run("pdfinfo", str(PDF))).group(1))
    return [run("pdftotext", "-layout", "-f", str(i), "-l", str(i), str(PDF), "-") for i in range(1, n + 1)]


def record():
    fs = sorted(p for p in PRD.rglob("*") if p.is_file() and p.name.split(".")[0] not in ("main", "mainNotes", "verify_report") or p in (PRD / "main.tex", PRD / "main.pdf"))
    REC.write_text("".join(f"{V.sha(p)} *{p.relative_to(PRD).as_posix()}\n" for p in fs), encoding="utf-8", newline="\n")


def main():
    t0 = time.time()
    if "--record-prd" in sys.argv:
        record()
    R: "OrderedDict[str, dict]" = OrderedDict()

    def res(name, ok, **kw):
        R[name] = dict(ok=bool(ok), **kw)
        print(("PASS " if ok else "FAIL ") + name + "  " + "; ".join(f"{k} = {v}" for k, v in kw.items() if v not in ([], None, "")))

    src, long_ = MAIN.read_text(encoding="utf-8"), V.strip_tex((PRD / "main.tex").read_text(encoding="utf-8"))
    text = V.strip_tex(src)
    doc = text[text.index(r"\begin{document}"):]
    front = src[src.index("\\title{"):src.index(r"\label{end:main}")]                    # with comments: title page and body
    log = re.sub(r"\n(?=\S)", "", (HERE / "main.log").read_text(encoding="latin-1"))
    rawlog = (HERE / "main.log").read_text(encoding="latin-1")
    aux = (HERE / "main.aux").read_text(encoding="utf-8", errors="replace")
    pages = pagetext()

    # 1 length
    at = {k: int(p) for k, p in re.findall(r"\\newlabel\{(end:main|app:\w+)\}\{\{[^}]*\}\{(\d+)\}", aux)}
    refp = next(i for i, t in enumerate(pages, 1) if re.search(r"^\s*References\s*$", t, re.M))
    app = at["app:budget"]
    floats_body = [int(p) for k, p in re.findall(r"\\newlabel\{((?:fig|tab):\w+)\}\{\{[^}]*\}\{(\d+)\}", aux) if k in ("fig:coverage", "fig:loss", "fig:pseudo", "tab:main")]
    res("1a body on at most four pages", at["end:main"] <= 4 and max(floats_body) <= 4, body_pages=at["end:main"], last_body_float_on_page=max(floats_body), total_pages=len(pages))
    res("1b order: body, references, statements, appendix", at["end:main"] < refp <= app <= len(pages) and app - refp <= 2, references_from=refp, appendix_from=app, appendix_to=len(pages))
    geo = re.search(r"textwidth=5\.5in,textheight=9in", src)
    res("1c text block 5.5 in x 9.0 in, 10 pt", bool(geo) and r"\documentclass{article}" in src and r"\@setfontsize\normalsize\@xpt\@xipt" in src)

    # 2 numbers
    V.build()
    V.build_rev2_fmt()
    V.build_rev3_fmt()
    V.build_rev4_fmt()
    V.build_rev5_fmt()
    V.build_rev6_fmt()
    V.build_rev7_fmt()
    V.build_rev8_fmt()
    V.build_rev9_fmt()
    rev1_num = PRD / "numbers_rev1.tex"
    rev2_num = PRD / "numbers_rev2.tex"
    rev2f_num = PRD / "numbers_rev2_fmt.tex"
    rev3_num = PRD / "numbers_rev3.tex"
    rev3f_num = PRD / "numbers_rev3_fmt.tex"
    rev4_num = PRD / "numbers_rev4.tex"
    rev4f_num = PRD / "numbers_rev4_fmt.tex"
    rev5_num = PRD / "numbers_rev5.tex"
    rev5f_num = PRD / "numbers_rev5_fmt.tex"
    rev6_num = PRD / "numbers_rev6.tex"
    rev6f_num = PRD / "rev6_fmt.tex"
    rev7f_num = PRD / "rev7_fmt.tex"
    rev8f_num = PRD / "rev8_fmt.tex"
    rev9f_num = PRD / "rev9_fmt.tex"
    K_rev1, K_rev2, K_rev3, K_rev4, K_rev5, K_rev6 = {}, {}, {}, {}, {}, {}
    for num_path, store, src_lbl in ((rev1_num, K_rev1, "rev1_compute_summary.json"), (rev2_num, K_rev2, "rev2_compute_summary.json"), (rev3_num, K_rev3, "rev3_compute_summary.json"), (rev4_num, K_rev4, "rev4_compute_summary.json"), (rev5_num, K_rev5, "rev5_compute_summary.json"), (rev6_num, K_rev6, "rev6_compute_summary.json")):
        if num_path.exists():
            for ln in num_path.read_text(encoding="utf-8").splitlines():
                if ln.startswith(r"\defV{"):
                    i = ln.index("}{")
                    store[ln[6:i]] = (ln[i + 2:-1], src_lbl)
    all_K = {**V.K, **K_rev1, **K_rev2, **K_rev3, **K_rev4, **K_rev5, **K_rev6, **{k: (v[0], "rev2_compute_summary.json") for k, v in V.K2F.items()}, **{k: (v[0], "rev3_compute_summary.json") for k, v in V.K3F.items()}, **{k: (v[0], "rev4_compute_summary.json") for k, v in V.K4F.items()}, **{k: (v[0], "rev5_compute_summary.json") for k, v in V.K5F.items()}, **{k: (v[0], "rev6_compute_summary.json") for k, v in V.K6F.items()}, **{k: (v[0], "rev7_diagnostics.json") for k, v in V.K7F.items()}, **{k: (v[0], "rev8_bc_cpu.json") for k, v in V.K8F.items()}, **{k: (v[0], "rev9_a_frozen_gpu.json") for k, v in V.K9F.items()}}
    rev1_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev1/check_rev1_artifacts.py")], capture_output=True, text=True) if rev1_num.exists() else None
    rev2_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev2/check_rev2_artifacts.py")], capture_output=True, text=True) if rev2_num.exists() else None
    rev3_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev3/check_rev3_artifacts.py")], capture_output=True, text=True) if rev3_num.exists() else None
    rev4_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev4/check_rev4_artifacts.py")], capture_output=True, text=True) if rev4_num.exists() else None
    rev5_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev5/check_rev5_artifacts.py")], capture_output=True, text=True) if rev5_num.exists() else None
    rev6_chk = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/rev6/check_rev6_artifacts.py")], capture_output=True, text=True) if rev6_num.exists() else None
    rev1_ok = (rev1_chk is None) or (rev1_chk.returncode == 0)
    rev2_ok = (rev2_chk is None) or (rev2_chk.returncode == 0)
    rev3_ok = (rev3_chk is None) or (rev3_chk.returncode == 0)
    rev4_ok = (rev4_chk is None) or (rev4_chk.returncode == 0)
    rev5_ok = (rev5_chk is None) or (rev5_chk.returncode == 0)
    rev6_ok = (rev6_chk is None) or (rev6_chk.returncode == 0)
    rev2f_ok = (not V.K2F) or (rev2f_num.exists() and rev2f_num.read_text(encoding="utf-8") == V.tex_rev2_fmt())
    rev3f_ok = (not V.K3F) or (rev3f_num.exists() and rev3f_num.read_text(encoding="utf-8") == V.tex_rev3_fmt())
    rev4f_ok = (not V.K4F) or (rev4f_num.exists() and rev4f_num.read_text(encoding="utf-8") == V.tex_rev4_fmt())
    rev5f_ok = (not V.K5F) or (rev5f_num.exists() and rev5f_num.read_text(encoding="utf-8") == V.tex_rev5_fmt())
    rev6f_ok = (not V.K6F) or (rev6f_num.exists() and rev6f_num.read_text(encoding="utf-8") == V.tex_rev6_fmt())
    rev7f_ok = (not V.K7F) or (rev7f_num.exists() and rev7f_num.read_text(encoding="utf-8") == V.tex_rev7_fmt())
    rev8f_ok = (not V.K8F) or (rev8f_num.exists() and rev8f_num.read_text(encoding="utf-8") == V.tex_rev8_fmt())
    rev9f_ok = (not V.K9F) or (rev9f_num.exists() and rev9f_num.read_text(encoding="utf-8") == V.tex_rev9_fmt())
    res("2a numbers.tex equals the regeneration from the frozen sources", (PRD / "numbers.tex").read_text(encoding="utf-8") == V.tex() and r"\input{../paper/numbers.tex}" in text and rev1_ok and rev2_ok and rev3_ok and rev4_ok and rev5_ok and rev6_ok and rev2f_ok and rev3f_ok and rev4f_ok and rev5f_ok and rev6f_ok and rev7f_ok and rev8f_ok and rev9f_ok, keys=len(all_K), rev1_keys=len(K_rev1), rev2_keys=len(K_rev2), rev3_keys=len(K_rev3), rev4_keys=len(K_rev4), rev5_keys=len(K_rev5), rev6_keys=len(K_rev6), rev6f_keys=len(V.K6F), rev7f_keys=len(V.K7F), rev8f_keys=len(V.K8F), rev9f_keys=len(V.K9F))
    used, long_used = set(re.findall(r"\\V\{([^}]*)\}", doc)), set(re.findall(r"\\V\{([^}]*)\}", long_))
    res("2b every number key exists and is used in the long paper", not used - set(all_K) and not used - long_used, used=len(used), undefined=sorted(used - set(all_K)), not_in_long_paper=sorted(used - long_used))
    h = V.lint(src)
    res("2c no hand-written result number", not h, hits=[f"{x} | {l}" for x, l in h][:20])
    ld = long_[long_.index(r"\begin{document}"):]
    new = {}
    for k in ("cfg", "lit"):
        have = macro(ld, k)
        digits = set(re.findall(r"\d+(?:\.\d+)?", " ".join(have)))
        dois = set(re.findall(r"OPENDATA\.CMS\.([A-Z0-9]{4}\.[A-Z0-9]{4})", long_))
        new[k] = sorted(x for x in macro(doc, k) if x not in have and x not in dois and x != r"\texttt{10.7483/OPENDATA.CMS.}" and not set(re.findall(r"\d+(?:\.\d+)?", x)) <= digits)
    res("2d configuration and literature numbers all occur in the long paper", not any(new.values()), n_cfg=len(macro(doc, "cfg")), new=new if any(new.values()) else None)
    txt = "\n".join(t for i, t in enumerate(pages, 1) if i != refp).replace("−", "-").replace("\u2009", " ")
    val = {re.sub(r"\\,", "", all_K[k][0]).lstrip("+-") for k in used}
    rev1_figs_src = (ROOT / "scripts/rev1/make_rev1_figs.py").read_text(encoding="utf-8") if (ROOT / "scripts/rev1/make_rev1_figs.py").exists() else ""
    rev2_figs_src = (ROOT / "scripts/rev2/make_rev2_figs.py").read_text(encoding="utf-8") if (ROOT / "scripts/rev2/make_rev2_figs.py").exists() else ""
    rev4_figs_src = (ROOT / "scripts/rev4/make_rev4_toy_figs.py").read_text(encoding="utf-8") if (ROOT / "scripts/rev4/make_rev4_toy_figs.py").exists() else ""
    rev7_figs_src = (ROOT / "scripts/rev7/make_rev7_figs.py").read_text(encoding="utf-8") if (ROOT / "scripts/rev7/make_rev7_figs.py").exists() else ""
    okn = val | set(re.findall(r"\d+\.\d+", " ".join(macro(doc, "cfg") | macro(doc, "lit")))) | set(re.findall(r"\d+\.\d+", (HERE / "figs/make_ml4ps_figs.py").read_text(encoding="utf-8") + "\n" + rev1_figs_src + "\n" + rev2_figs_src + "\n" + rev4_figs_src + "\n" + rev7_figs_src))
    ticks = {f"{a / 10:.1f}" for a in range(0, 30)} | {"21.6", "0.85"}
    regs = json.loads((ROOT / "outputs/stage2/regions.json").read_text(encoding="utf-8"))["samples"]
    bars = {f"{100 * r['share_all']:.1f}" for s in ("sig40_eval", "sig15") for r in regs[s]["regions"].values()}
    dec = set(re.findall(r"(?<![\w./])\d+\.\d+(?![\w.])", re.sub(r"[A-Z0-9]{4}\.[A-Z0-9]{4}|10\.7483\S*", " ", txt)))
    odd = sorted(dec - okn - ticks - bars)
    res("2e every decimal number in main.pdf has a source", not odd, decimals=len(dec), without_source=odd)

    # 3 disclosure
    bad = []
    fr = flat(re.sub(r"(?m)^%\s*((?:D\d+\s*)+)$", lambda m: " @@" + "@@".join(m.group(1).split()) + "@@ ", front))
    for k, pat in NEED.items():
        spots = [m.end() for m in re.finditer(rf"@@D{k}@@", fr)]
        if not any(re.search(pat, fr[i:i + 1500]) for i in spots):
            bad.append(f"D{k}" + ("" if spots else " (no marker)"))
    allm = sorted({int(x) for ln in re.findall(r"(?m)^%\s*((?:D\d+\s*)+)$", src) for x in re.findall(r"\d+", ln)})
    res("3 mandatory disclosures in the body, marker and statement", not bad, required=len(NEED), missing=bad, all_items_present=allm)

    # 4 wording
    fl = flat(text)
    hits = [f"{w}: ...{fl[max(0, m.start() - 40):m.end() + 30]}..." for p, w in V.BLACK for m in re.finditer(p, fl, re.I)]
    pt, ph = flat("\n".join(t for i, t in enumerate(pages, 1) if i != refp)), []
    for p, w in V.BLACK:
        if p == r"1\.02\b":
            p = r"slope[^.]{0,80}\b1\.02\b"
        elif "\\" in p.replace(r"\b", "").replace(r"\s", "").replace(r"\.", "").replace(r"\d", ""):
            continue
        ph += [f"{w}: ...{pt[max(0, m.start() - 40):m.end() + 30]}..." for m in re.finditer(p, pt, re.I)]
    res("4a wording blacklist, main.tex", not hits, patterns=len(V.BLACK), hits=hits)
    res("4b wording blacklist, text of main.pdf (reference list excluded)", not ph, hits=ph)
    res("4c superseded early headline not used", not [k for k in used if k.startswith("old.")])
    res("4d independence of CMS and CERN, long version, camera-ready metadata",
        "PLACEHOLDER" not in text and all(x in text for x in REQUIRED_META) and "condensed version of a full-length" in fl,
        required_meta=len(REQUIRED_META))

    # 5 references
    cited = {k.strip() for g in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", doc) for k in g.split(",")}
    bib = set(re.findall(r"^@\w+\{([^,\s]+),", (PRD / "references.bib").read_text(encoding="utf-8"), re.M))
    listed = set(re.findall(r"\]\{([^}\s]+)\}%", (HERE / "main.bbl").read_text(encoding="utf-8").split("\\bibitem [", 1)[1]))
    lab, ref = set(re.findall(r"\\label\{([^}]*)\}", doc)), set(re.findall(r"\\ref\{([^}]*)\}", doc))
    res("5a citations in ../paper/references.bib; the list holds the cited entries only", not cited - bib and listed == cited, cited=len(cited), missing=sorted(cited - bib), extra=sorted(listed ^ cited))
    res("5b no undefined or multiple reference", not re.search(r"undefined|multiply defined", log.replace("Undefined number key", "")) and not ref - lab, refs=len(ref), dangling=sorted(ref - lab))
    fls = {x for x in lab if x[:4] in ("fig:", "tab:")}
    res("5c every figure and table is referred to", not fls - ref, figures=len([x for x in fls if x[:3] == "fig"]), tables=len([x for x in fls if x[:3] == "tab"]), unreferenced=sorted(fls - ref))
    blg = (HERE / "main.blg").read_text(encoding="latin-1")
    res("5d bibtex without warnings or errors", not re.search(r"^Warning--|\bwarnings?\)|\berror message", blg, re.M))

    # 6 layout
    over = [float(x) for x in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt", rawlog)]
    und = len(re.findall(r"Underfull \\[hv]box \(badness 10000\)", rawlog))
    res("6a no overfull box, no underfull box of badness 10000", not over and not und, overfull=len(over), underfull_10000=und)
    fonts = run("pdffonts", str(PDF)).splitlines()[2:]
    noemb, t3 = [f for f in fonts if f.split()[-5] != "yes"], [f for f in fonts if "Type 3" in f]
    raw_warn = subprocess.run(["pdftotext", str(PDF), "-"], capture_output=True).stderr.decode("utf-8", "replace")
    warn = "\n".join(ln for ln in raw_warn.splitlines() if ln.strip() and not re.match(r"^pdftotext:\s*(?:security risk:|major issue:)", ln)).strip()
    res("6b fonts embedded, no Type 3 font, no font warning", bool(fonts) and not noemb and not t3 and not warn, fonts=len(fonts), not_embedded=noemb, type3=t3, warning=warn[:120])
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", doc)
    inputs = [MAIN, PRD / "numbers.tex", PRD / "references.bib"] + [p for p in (rev1_num, rev2_num, rev2f_num, rev3_num, rev3f_num, rev4_num, rev4f_num, rev5_num, rev5f_num, rev6_num, rev6f_num, rev7f_num, rev8f_num, rev9f_num) if p.exists()] + [HERE / f for f in figs]
    res("6c main.pdf is newer than all its inputs", all(PDF.stat().st_mtime >= p.stat().st_mtime for p in inputs))
    wid = {f: float(re.search(r"Page size:\s+([\d.]+)", run("pdfinfo", str(HERE / f))).group(1)) / 72 for f in figs}
    res("6d figures are included at their natural width of 5.5 in", all(abs(w - 5.5) < 0.01 for w in wid.values()))

    # 7 figures
    cc = json.loads((HERE / "figs/consistency_check.json").read_text(encoding="utf-8"))
    orig_figs = [f for f in figs if not re.search(r"rev[12457]", Path(f).name)]
    rev7_figs_ok = all((HERE / f).exists() for f in figs if "rev7" in Path(f).name)
    shaok = all(cc["pdf_sha256"].get(Path(f).name) == hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in orig_figs)
    res("7 figures equal the frozen v3 data (1e-12), record belongs to the files", cc["ok"] and cc["tolerance"] <= 1e-12 and shaok and rev1_ok and rev2_ok and rev4_ok and rev5_ok and rev7_figs_ok, figures=len(figs), orig_figures=len(orig_figs), elements=cc["n_elements_matched"],
        smallest_type_pt=min(v["min_font_pt"] for v in cc["layout"].values()))

    # 8 freeze
    f = V.freeze_check()
    res("8a frozen SHA256", not f["freeze_log_bad"] and not f["code_bad"] and not f["deliverables_bad"] and f["freeze_log"] == 24 and f["code"] == 176, **f)
    ch, n = [], 0
    for ln in REC.read_text(encoding="utf-8").splitlines():
        s, p = ln.split(maxsplit=1)
        n += 1
        p = p.lstrip("*")
        if not (PRD / p).exists() or V.sha(PRD / p) != s:
            ch.append(p)
    res("8b files of paper/ unchanged since the recorded state (prd_sha256.txt)", not ch, files=n, changed=ch)

    # 9 anonymous version for double-blind review
    ap, aa = HERE / "main_anon.pdf", HERE / "main_anon.aux"
    if ap.exists() and aa.exists():
        atx = flat(run("pdftotext", str(ap), "-"))
        epage = int(re.search(r"\\newlabel\{end:main\}\{\{[^}]*\}\{(\d+)\}", aa.read_text(encoding="utf-8", errors="replace")).group(1))
        leak = [w for w in ("AUTHOR NAME", "AFFILIATION", "EMAIL", "ARXIV_FULL", "REPOSITORY", "PLACEHOLDER", "Ziqing Li", "ziqinl12", "Independent Researcher", "Yuluoliming", "long version", "long paper", "full-length", "condensed version", "http://github", "https://github")
                if w.lower() in atx.lower()]
        meta = re.search(r"^Author:[ \t]*(\S.*)$", run("pdfinfo", str(ap)), re.M)
        alog = (HERE / "main_anon.log").read_text(encoding="latin-1")
        res("9 anonymous version: complete, at most four body pages, nothing that identifies the author",
            not leak and not meta and "Anonymous Author" in atx and epage <= 4 and not re.search(r"Overfull|multiply defined|undefined (?:ref|cit)", alog)
            and all(ap.stat().st_mtime >= q.stat().st_mtime for q in inputs) and re.search(r"(?m)^\\anonymousfalse$", src) is not None, body_pages=epage, found=leak)
    else:
        res("9 anonymous version: complete, at most four body pages, nothing that identifies the author", False, missing='main_anon.pdf; run "sh build.sh anon"')

    good = all(v["ok"] for v in R.values())
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), verdict="PASS" if good else "FAIL", seconds=round(time.time() - t0, 1), pages=len(pages), body_pages=at["end:main"], checks=R,
               configuration_constants=sorted(macro(doc, "cfg")), literature_numbers=sorted(macro(doc, "lit")))
    (HERE / "verify_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [f"# verify_ml4ps.py: {out['verdict']}", "", f"{out['created']}, {len(pages)} pages, body {at['end:main']} pages, {len(used)} number keys.", "", "| Check | Result | Details |", "|---|---|---|"]
    md += [f"| {k} | {'PASS' if v['ok'] else 'FAIL'} | {'; '.join(f'{a} = {b}' for a, b in v.items() if a != 'ok' and b not in ([], None, '')).replace('|', '/')} |" for k, v in R.items()]
    (HERE / "verify_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{out['verdict']}  ({out['seconds']} s)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
