# DEVIANT

**Testing a $K^0_S$-based displaced-track calibration for displaced-jet taggers with CMS Open Data**

> **Notice:** This independent study uses public proton-proton collision data and full simulation released by the CMS Collaboration through the CERN Open Data portal (Run2016G/H, $\sqrt{s}=13\text{ TeV}$, UL2016 MiniAODv2). Neither the CMS Collaboration nor CERN endorses this work.

## Repository Structure

- `src/` — Core analysis modules (MiniAOD track/jet decoding, $K^0_S$ geometric reconstruction, calibration model, taggers, and propagation utilities).
- `scripts/` — Staged pipeline scripts (`gate0/`, `stage1/`, `stage2/`, `stage2c/`, and read-only Revision 1 diagnostics in `scripts/rev1/`).
- `configs/` — Frozen analysis rules, dataset lists, SHA-256 freeze log (`configs/freeze_log.json`), and locked code manifest (`configs/manifests/paper_freeze_code.json`).
- `tests/` — Unit and regression test suites (including `tests/test_rev1.py`).
- `models/` — Frozen trained displaced-jet taggers (LightGBM BDT and PyTorch ParT, 5 seeds each).
- `outputs/` — Frozen calibration interfaces (`stage2/`, `stage2c/`), paper figures (`paper_figs_v3/`), `PAPER_FREEZE_MANIFEST.md`, and Revision 1 summary outputs (`outputs/rev1/`). Raw/skimmed parquet tables (`data/`, `outputs/gate0/`) and per-replica caches are excluded; all input datasets are publicly hosted on the CERN Open Data portal (DOIs listed in Appendix A of the manuscript).
- `paper/` — Physical Review D long manuscript (`main.tex`, `main.pdf`, auto-generated macros `numbers.tex` / `numbers_rev1.tex`, `references.bib`, `figs/`, and `verify_paper.py`).
- `paper_ml4ps/` — Condensed 4-page ML4PS companion manuscript (`main.tex`, `main.pdf`, `main_anon.pdf`, `figs/`, and `verify_ml4ps.py`).

## Verification & Integrity Checks

```bash
# 1. Verify frozen records (24/24) and locked code files (176/176)
python -B scripts/stage2c/make_freeze_manifest.py --check

# 2. Run Revision 1 unit tests and artifact checks
python -m pytest tests/test_rev1.py -v
python -B scripts/rev1/check_rev1_artifacts.py

# 3. Verify PRD and ML4PS manuscripts (numbers, macros, disclosures, fonts, layout)
python -B paper/verify_paper.py
python -B paper_ml4ps/verify_ml4ps.py
```
