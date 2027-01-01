"""Check paper macros, figure provenance and the frozen manifest."""
import hashlib
import io
import re
import subprocess

from gen_rev4_numbers import MAP, REPORT, SUMMARY, TEX, entries, render, report
from make_rev4_toy_figs import FIGURES, HEADER, TOY_SOURCE, build, layout_input, prd
from rev4_common import OUT, ROOT, SOURCES, read, np
from rev4_toys_all_branches import assert_toy_identities
from PIL import Image
import pymupdf

LAUNCHER = r'C:\Program Files\PyManager\python.exe'
DEFINITION = re.compile(r'^\\defV\{([^}]+)\}\{(.+)\}$',re.MULTILINE)


def check_macros(summary):
    assert summary['packages']=={k:read(OUT/f) for k,f in SOURCES.items()}
    sources = {SOURCES[k]:v for k,v in summary['packages'].items()}
    macros = entries(summary)
    body = TEX.read_text(encoding='ascii')
    old = set()
    for p in TEX.parent.glob('numbers*.tex'):
        if p!=TEX:
            old.update(re.findall(r'(?m)^\\defV\{([^}]+)\}',p.read_text(encoding='utf8')))
    definitions = DEFINITION.findall(body)
    assert len(definitions)==len(macros)==len({k for k,_ in definitions})
    assert all(k.startswith('rev4.') and k not in old for k,_ in definitions)
    for key,value in definitions:
        spec = macros[key]
        v = sources[spec.file]
        for part in spec.path:
            v = v[part]
        assert (v,spec.display())==(spec.value,value),key
    assert render(macros)==(body,MAP.read_text(encoding='utf8'))
    assert report(summary)==REPORT.read_text(encoding='utf8')
    return len(macros)


def check_figures():
    source_id = hashlib.sha256(TOY_SOURCE.read_bytes()).hexdigest()
    inputs = layout_input(read(TOY_SOURCE))
    saved = read(OUT/'rev4_figure_layout.json')
    for stem,(_,_,width,_) in FIGURES.items():
        path = ROOT/stem
        pdf,png = path.with_suffix('.pdf'),path.with_suffix('.png')
        with pymupdf.open(pdf) as doc:
            assert len(doc)==1 and abs(doc[0].rect.width/72-width)<1e-9
            assert doc.metadata['subject']==source_id
            words = doc[0].get_text()
            assert HEADER in words and not re.search(r'\bBLACK\b',words,re.I)
        # Poppler returns the table on stdout. MiKTeX may print update or
        # elevation notices on stderr during a successful invocation.
        proc = subprocess.run(['pdffonts',str(pdf)],capture_output=True,text=True,check=True)
        fonts = proc.stdout.splitlines()[2:]
        assert fonts and all(re.search(r'(?:CID )?TrueType\s+\S+\s+yes\s+',line) for line in fonts),fonts
        fig,checks = build(inputs,stem)
        assert checks==saved[stem]
        buffer = io.BytesIO()
        fig.savefig(buffer,format='png',dpi=300)
        prd.plt.close(fig)
        buffer.seek(0)
        with Image.open(png) as actual,Image.open(buffer) as generated:
            assert actual.width==width*300 and all(abs(d-300)<.01 for d in actual.info['dpi'])
            assert actual.info['ToySourceSHA256']==source_id
            np.testing.assert_array_equal(np.asarray(actual),np.asarray(generated))
        print(f'PASS {path.name}, embedded TrueType, {checks["min_font_pt"]:.1f} pt minimum, 300 dpi',flush=True)


def main():
    summary = read(SUMMARY)
    count = check_macros(summary)
    h,z,t = (summary['packages'][k] for k in ('highpt','control','toys'))
    assert all(r['disjoint_overlap']==0 for r in h['candidate_rows'].values())
    for rows in z['mother_26'].values():
        np.testing.assert_allclose([r['legacy_reconstructed_N26'] for r in rows.values()],
                                   [r['cached_N26'] for r in rows.values()],rtol=1e-5)
    assert all(z['mother_26']['Z'][str(i)]['mass']['M']['at_bound'] for i in (5,16))
    assert_toy_identities(t)
    print(f'PASS {count} macros, source map, report and numerical identities',flush=True)
    check_figures()
    subprocess.run([LAUNCHER,'-B',str(ROOT/'scripts/stage2c/make_freeze_manifest.py'),'--check'],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
