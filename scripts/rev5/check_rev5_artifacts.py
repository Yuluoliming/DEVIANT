"""Check Revision 5 values, numeric sources, figure, and protected files."""
import io
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from rev5_common import FROZEN, LAUNCHER, OUT, R3, R4, R4_TOYS, R4_Z, ROOT, TOYS, Z, np, read, sha256
from gen_rev5_numbers import MAP, REPORT, SUMMARY, TEX, SOURCES, build_summary, entries, render, report
from make_rev5_toy_figure import FIGURE, HEADER, OLD, build, prd
from check_rev1_artifacts import pdf_fonts
from PIL import Image
import pymupdf

sys.path.insert(0, str(ROOT/'paper'))
from verify_paper import BLACK

KEY = re.compile(r'(?m)^\\defV\{([^}]+)\}')


def check_frozen():
    proc = subprocess.run([LAUNCHER, '-B', 'scripts/stage2c/make_freeze_manifest.py', '--check'],
                          cwd=ROOT, check=True, capture_output=True, text=True)
    assert '24 entries, 24 match, mismatches []' in proc.stdout
    assert '176 files, 176 match, mismatches []' in proc.stdout
    snapshot = read(OUT/'protected_sha256.json')
    manuscripts = {'paper/main.tex', 'paper_ml4ps/main.tex'}
    differences = [p for p, digest in snapshot.items() if p not in manuscripts and sha256(ROOT/p) != digest]
    assert not differences, differences
    print(proc.stdout.strip())
    print(f'PASS SHA-256 of {len(snapshot) - len(manuscripts)} protected non-manuscript workspace files')


def check_macros():
    summary = read(SUMMARY)
    assert summary == build_summary()
    macro = entries(summary)
    body = TEX.read_text(encoding='ascii')
    old_files = sorted(p for p in TEX.parent.glob('numbers*.tex') if p != TEX)
    old = {k for p in old_files for k in KEY.findall(p.read_text(encoding='utf8'))}
    actual = KEY.findall(body)
    assert len(actual) == len(macro) == len(set(actual))
    assert set(actual) == set(macro) and all(k.startswith('rev5.') for k in actual) and not (set(actual) & old)
    json_files = {p.name:read(p) for p in SOURCES.values()}
    for key, item in macro.items():
        value = json_files[item.file]
        for component in item.path:
            value = value[component]
        assert value == item.value, key
    assert render(macro) == (body, MAP.read_text(encoding='utf8'))
    assert report(summary) == REPORT.read_text(encoding='utf8')
    with tempfile.TemporaryDirectory(prefix='deviant_rev5_tex_') as tmp:
        path = Path(tmp)/'smoke.tex'
        loads = [rf'\input{{{p.as_posix()}}}' for p in [*old_files, TEX]]
        uses = [rf'\noindent\V{{{k}}}\par' for k in actual]
        path.write_text('\n'.join([r'\documentclass{article}', *loads, r'\begin{document}', *uses,
                                   r'\end{document}']) + '\n', encoding='ascii')
        proc = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', path.name],
                              cwd=tmp, capture_output=True, text=True, errors='replace')
        assert proc.returncode == 0 and path.with_suffix('.pdf').exists(), proc.stdout[-3000:] + proc.stderr
    print(f'PASS {len(actual)} macros, JSON pointers and LaTeX expansion with all {len(old_files)} prior macro files')


def check_sources():
    toy = read(TOYS)
    sources = [R4_TOYS, FROZEN/'paired_null.json', FROZEN/'fourfold_closure.json', FROZEN/'toys_summary.json',
               FROZEN/'budget_m40_p4.json', R4/'rev4_highpt_disjoint.json', R3/'rev3_toys_updated.json']
    assert toy['source_sha256'] == {p.name:sha256(p) for p in sources}
    assert read(Z)['source_sha256'] == sha256(R4_Z)


def pdf_pixels(doc):
    pix = doc[0].get_pixmap(dpi=300)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)


def check_panel_pixels(new, regenerated, old):
    assert new.shape == old.shape
    np.testing.assert_array_equal(new, regenerated)
    boundary = new.shape[1] // 2
    np.testing.assert_array_equal(new[:, boundary:], old[:, boundary:])
    assert np.any(new[:, :boundary] != old[:, :boundary])


def check_figure():
    audit = read(TOYS)
    digest, r4_digest = sha256(TOYS), sha256(R4_TOYS)
    pdf, png = (FIGURE.with_suffix(f'.{fmt}') for fmt in ('pdf', 'png'))
    fonts, min_pt = pdf_fonts(pdf, 7.)
    assert min_pt >= 7.5 - 1e-5
    fig, details = build(audit, read(R4_TOYS))
    buf = {fmt:io.BytesIO() for fmt in ('png', 'pdf')}
    for fmt, b in buf.items():
        fig.savefig(b, format=fmt, dpi=300)
        b.seek(0)
    prd.plt.close(fig)
    old = ROOT/OLD
    with pymupdf.open(pdf) as doc, pymupdf.open(old.with_suffix('.pdf')) as prior, \
         pymupdf.open(stream=buf['pdf'].getvalue(), filetype='pdf') as regen:
        assert doc.metadata['subject'] == digest and doc.metadata['keywords'] == r4_digest
        text = ' '.join(doc[0].get_text().split())
        assert HEADER in text and text.count('track-loss efficiency shift') == 2
        assert all(not re.search(p, text, re.I) for p, _ in BLACK)
        check_panel_pixels(pdf_pixels(doc), pdf_pixels(regen), pdf_pixels(prior))
    with Image.open(png) as actual, Image.open(buf['png']) as regen, Image.open(old.with_suffix('.png')) as prior:
        assert actual.width == 2100 and all(abs(d - 300) < .01 for d in actual.info['dpi'])
        assert actual.info['ToySourceSHA256'] == digest and actual.info['R4ToySourceSHA256'] == r4_digest
        check_panel_pixels(np.asarray(actual), np.asarray(regen), np.asarray(prior))
    print(f'PASS Figure 13 PDF/PNG pixel reproduction, R4 panel (b) identity, source SHA-256, '
          f'{fonts} embedded TrueType fonts, {min(min_pt, details["min_font_pt"]):.2f} pt minimum, 300 dpi')


def main():
    check_sources()
    check_macros()
    check_figure()
    check_frozen()


if __name__ == '__main__':
    main()
