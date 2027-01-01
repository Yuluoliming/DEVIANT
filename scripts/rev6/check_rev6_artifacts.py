"""Validate Revision 6 input hashes, macro provenance, LaTeX, and freeze."""
from pathlib import Path
import re
import subprocess
import tempfile

from rev6_common import LAUNCHER, OUT, PRODUCTS, ROOT, read, sha256
from gen_rev6_numbers import MAP, REPORT, SUMMARY, TEX, build_summary, entries, render, report

DEFINITION = re.compile(r'(?m)^\\defV\{([^}]+)\}')


def check_frozen():
    p = subprocess.run([LAUNCHER,'-B','scripts/stage2c/make_freeze_manifest.py','--check'],
                       cwd=ROOT,check=True,text=True,capture_output=True)
    assert '24 entries, 24 match, mismatches []' in p.stdout
    assert '176 files, 176 match, mismatches []' in p.stdout
    protected = read(OUT/'protected_sha256.json')
    assert 'paper/main.tex' not in protected and 'paper_ml4ps/main.tex' not in protected
    expected = {f.relative_to(ROOT).as_posix() for f in (ROOT/'paper').glob('numbers*.tex') if f!=TEX}
    assert expected <= protected.keys()
    changed = [k for k,v in protected.items() if sha256(ROOT/k)!=v]
    assert not changed, changed
    print(p.stdout.strip())
    print(f'PASS SHA-256 for {len(protected)} protected non-manuscript files')


def check_sources(summary):
    from rev6_coverage_inbin import source_paths as coverage_sources
    from rev6_score_salts import source_paths as salt_sources
    from rev6_stats_audit import SOURCES as stats_sources

    expected = dict(coverage=coverage_sources(), highpt=salt_sources('highpt'),
                    removal=salt_sources('removal'), stats=stats_sources)
    hashes = {}
    for package, paths in expected.items():
        book = summary['packages'][package]['source_sha256']
        assert set(book)=={p.relative_to(ROOT).as_posix() for p in paths},package
        for key,digest in book.items():
            if key not in hashes:
                hashes[key] = sha256(ROOT/key)
            assert hashes[key]==digest,(package,key)
    print(f'PASS SHA-256 for {len(hashes)} distinct inputs and all four diagnostic JSON files')


def check_macros(summary):
    catalog = entries(summary)
    body = TEX.read_text(encoding='ascii')
    actual = DEFINITION.findall(body)
    old = sorted(p for p in TEX.parent.glob('numbers*.tex') if p!=TEX)
    old_keys = {k for p in old for k in DEFINITION.findall(p.read_text(encoding='utf8'))}
    assert len(actual)==len(set(actual))==len(catalog) and set(actual)==set(catalog)
    assert all(k.startswith('rev6.') and k not in old_keys for k in actual)
    files = {p.name:read(p) for p in PRODUCTS.values()}
    for key,item in catalog.items():
        value = files[item.file]
        for slot in item.path:
            value = value[slot]
        assert value==item.value,key
    assert render(catalog)==(body, MAP.read_text(encoding='utf8'))
    assert report(summary)==REPORT.read_text(encoding='utf8')
    with tempfile.TemporaryDirectory(prefix='deviant_rev6_tex_') as temp:
        tex = Path(temp)/'smoke.tex'
        inputs = [rf'\input{{{p.as_posix()}}}' for p in [*old,TEX]]
        uses = [rf'\noindent\V{{{k}}}\par' for k in actual]
        tex.write_text('\n'.join([r'\documentclass{article}',*inputs,r'\begin{document}',*uses,r'\end{document}'])+'\n',
                       encoding='ascii')
        run = subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',tex.name],
                             cwd=temp,capture_output=True,text=True,errors='replace')
        assert run.returncode==0 and tex.with_suffix('.pdf').exists(),run.stdout[-3000:]+run.stderr
    print(f'PASS {len(actual)} macros, source pointers and LaTeX expansion with all {len(old)} prior macro files')


def main():
    summary = read(SUMMARY)
    assert summary==build_summary()
    check_sources(summary)
    check_macros(summary)
    check_frozen()


if __name__=='__main__':
    main()
