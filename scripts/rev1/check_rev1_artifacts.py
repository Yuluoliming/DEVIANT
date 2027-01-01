"""Check Revision 1 source numbers, figure typography, regression tests and freeze."""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys

from gen_rev1_numbers import MAP, ROOT, TEX, catalog, render
from make_rev1_figs import ML, ML_STEMS, PRD, PRD_STEMS

MACRO = re.compile(r"\\defV\{([A-Za-z0-9_.]+)\}\{(.+)\}")
DECIMAL = re.compile(r"-?\d+(?:\.(\d+))?")
SCIENTIFIC = re.compile(r"\\ensuremath\{(-?\d+\.\d+)\\times 10\^\{(-?\d+)\}\}")
MIN_PRINT_PT = 7.5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_macros():
    c = catalog()
    used = {}
    original = (TEX.parent / "numbers.tex").read_text(encoding="utf-8")
    old_keys = set(re.findall(r"(?m)^\\defV\{([^{}]+)\}", original))
    disk = TEX.read_text(encoding="utf-8")
    for line in disk.splitlines():
        if not line or line.startswith("%"):
            continue
        match = MACRO.fullmatch(line)
        require(match, f"Malformed numeric macro: {line}")
        key, display = match.groups()
        require(key not in used and key not in old_keys, f"Duplicate macro key: {key}")
        require(key in c.numbers, f"Unexpected macro key: {key}")
        used[key] = display
        numeric = display.replace(r"\,", "")
        decimal = DECIMAL.fullmatch(numeric)
        scientific = SCIENTIFIC.fullmatch(numeric)
        if decimal:
            shown = float(numeric)
            unit = 10.0 ** -len(decimal[1] or "")
        elif scientific:
            mantissa, exponent = scientific.groups()
            shown = float(mantissa) * 10.0 ** int(exponent)
            unit = 10.0 ** (int(exponent) - len(mantissa.split(".")[1]))
        else:
            raise ValueError(f"{key} is not a finite numeric rendering: {display}")
        expected = c.numbers[key].value(c.data)
        require(abs(shown - expected) <= (0.5 + 1e-10) * unit,
                f"{key} renders as {shown} but sources yield {expected}")
    require(used.keys() == c.numbers.keys(), f"Missing macros: {sorted(c.numbers.keys() - used.keys())}")
    expected_tex, expected_map = render(c)
    require(disk == expected_tex, f"Stale or edited macro file: {TEX}")
    require(MAP.read_text(encoding="utf-8") == expected_map, f"Stale or edited source map: {MAP}")
    print(f"PASS {len(used)} macros checked individually against numeric sources and the source map", flush=True)


def pdf_fonts(path, print_width_in):
    import pymupdf
    from fontTools.ttLib import TTFont

    run = subprocess.run(["pdffonts", str(path)], check=True, capture_output=True, text=True)
    err_lines = [ln for ln in run.stderr.splitlines() if ln.strip() and not re.match(r"^pdffonts:\s*(?:security risk:|major issue:)", ln)]
    require(not err_lines, f"{path.name}: pdffonts diagnostics: {err_lines}")
    rows = run.stdout.splitlines()[2:]
    require(rows, f"{path.name}: pdffonts found zero fonts")
    for row in rows:
        require("TrueType" in row and "Type 3" not in row, f"{path.name}: non-TrueType font: {row}")
        require(row.split()[-5] == "yes", f"{path.name}: font is not embedded: {row}")

    pymupdf.TOOLS.mupdf_warnings(reset=True)
    sizes = []
    with pymupdf.open(path) as doc:
        require(len(doc) == 1, f"{path.name}: expected a one-page figure")
        page = doc[0]
        scale = 72 * print_width_in / page.rect.width
        require(abs(scale - 1.0) < 0.001, f"{path.name}: width does not match its intended print size")
        fonts = {row[0] for row in page.get_fonts(full=True)}
        require(fonts, f"{path.name}: PyMuPDF found zero fonts")
        for xref in fonts:
            name, extension, subtype, payload = doc.extract_font(xref)
            require(bool(payload) and subtype != "Type3", f"{path.name}: invalid font {name} ({extension}, {subtype})")
            with TTFont(io.BytesIO(payload)) as font:
                require("glyf" in font, f"{path.name}: {name} has no TrueType outlines")
        text = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
        for block in text["blocks"]:
            for line in block.get("lines", []):
                sizes.extend(span["size"] * scale for span in line["spans"] if span["text"].strip())
        require(sizes and min(sizes) >= MIN_PRINT_PT - 0.01,
                f"{path.name}: minimum printed type is {min(sizes, default=0):.2f} pt")
        require("Public CMS 2016 data" in page.get_text(), f"{path.name}: missing neutral data label")
        page.get_pixmap()
    warning = pymupdf.TOOLS.mupdf_warnings(reset=True)
    require(not warning.strip(), f"{path.name}: PyMuPDF diagnostics: {warning}")
    return len(fonts), min(sizes)


def check_figures():
    from PIL import Image

    expected = {PRD / f"{stem}.pdf" for stem in PRD_STEMS}
    expected.update(ML / f"{stem}.pdf" for stem in ML_STEMS)
    available = set(PRD.glob("fig1[123]_*.pdf")) | set(PRD.glob("*_rev1.pdf")) | set(ML.glob("*_rev1.pdf"))
    require(expected <= available, f"Missing PDFs: {sorted(str(p) for p in expected - available)}")
    for path in sorted(available):
        width = 5.5 if path.parent == ML else 7.0
        font_count, min_pt = pdf_fonts(path, width)
        with Image.open(path.with_suffix(".png")) as png:
            require(png.format == "PNG", f"{path.name}: missing valid PNG counterpart")
            require(all(abs(dpi - 300.0) < 0.1 for dpi in png.info.get("dpi", (0, 0))),
                    f"{path.name}: PNG resolution is not 300 dpi")
            require(abs(png.width / 300 - width) < 0.01, f"{path.name}: PNG print width differs from PDF")
            png.verify()
        print(f"PASS {path.name}: {font_count} embedded TrueType fonts, min {min_pt:.2f} pt, zero font warnings, 300 dpi PNG",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-only", action="store_true", help="skip the two regression subprocesses")
    args = parser.parse_args()
    check_macros()
    check_figures()
    if not args.artifacts_only:
        subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "tests" / "test_rev1.py"), "-v"],
                       cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "stage2c" / "make_freeze_manifest.py"), "--check"],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
