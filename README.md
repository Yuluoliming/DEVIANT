# DEVIANT

**Testing a $K^0_S$-based displaced-track calibration for displaced-jet taggers with CMS Open Data**

> **Notice:** This independent study uses public proton-proton collision data and full simulation released by the CMS Collaboration through the CERN Open Data portal (Run2016G/H, $\sqrt{s}=13\text{ TeV}$, UL2016 MiniAODv2). Neither the CMS Collaboration nor CERN endorses this work.

## Repository Structure

- `src/` — Core analysis modules (MiniAOD track/jet decoding, $K^0_S$ geometric reconstruction, calibration model, taggers, and propagation utilities).
- `scripts/` — Staged pipeline scripts (`gate0/`, `stage1/`, `stage2/`, `stage2c/`, and read-only post-freeze audit packages `rev1/`–`rev7/`).
- `configs/` — Frozen analysis rules, dataset manifests, SHA-256 freeze log (`configs/freeze_log.json`), locked code manifest (`configs/manifests/paper_freeze_code.json`), and an OS-safe copy of the CMS 2016 golden JSON (`configs/golden_json_2016.txt`).
- `tests/` — Unit and regression test suites (`test_rev1.py`, `test_rev3.py`–`test_rev7.py`).
- `models/` — Frozen trained displaced-jet taggers (LightGBM BDT and PyTorch ParT, 5 seeds each).
- `outputs/` — Frozen calibration interfaces (`stage2/`, `stage2c/`), paper figures (`paper_figs_v3/`), `PAPER_FREEZE_MANIFEST.md`, and audit outputs (`rev1/`–`rev7/`, including `outputs/rev7/technical_audit_log.md` and `outputs/rev7/file_manifest.json`).
- `paper/` — Physical Review D long manuscript (`main.tex`, `main.pdf`, auto-generated macros `numbers*.tex` and `rev6_fmt.tex`/`rev7_fmt.tex`, `references.bib`, `figs/`, and `verify_paper.py`).
- `paper_ml4ps/` — Condensed 4-page ML4PS companion manuscript (`main.tex`, `main.pdf`, `main_anon.pdf`, `figs/`, and `verify_ml4ps.py`).
- `requirements.txt` — Pinned Python dependency versions tested with this repository.
- `LICENSE` — MIT License.

## Reproducibility & Fresh-Clone Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Restore the golden JSON for freeze-manifest verification** (stored under `configs/golden_json_2016.txt` instead of `data/aux/...` because Windows NTFS reserves the path segment `aux`):
   ```bash
   # POSIX / Git Bash
   mkdir -p data/aux/golden_json && cp configs/golden_json_2016.txt data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt

   # Windows PowerShell
   New-Item -ItemType Directory -Force data\aux\golden_json | Out-Null; Copy-Item configs\golden_json_2016.txt data\aux\golden_json\Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt
   ```
3. **Raw / intermediate data note:** Large raw/skimmed parquet tables (`data/`, `outputs/gate0/`) and per-replica pickle caches are excluded from Git. Re-running the full calibration fits or tagger training from scratch requires streaming the public CMS Open Data MiniAOD files listed in `configs/manifests/` and `outputs/rev7/file_manifest.json` (DOIs in Appendix A of `paper/main.pdf`). All frozen calibration interfaces, budgets, summary JSONs, trained models, and manuscript verification scripts run directly from this repository.

## Verification & Integrity Checks

```bash
# 1. Verify frozen records (24/24) and locked code files (176/176)
python -B scripts/stage2c/make_freeze_manifest.py --check

# 2. Run regression tests (24+ tests across Revisions 1, 3–7)
python -m pytest tests/test_rev1.py tests/test_rev3.py tests/test_rev4.py tests/test_rev5.py tests/test_rev6.py tests/test_rev7.py -v

# 3. Verify Revision 6 artifacts (118 inputs, 1,088 macros, 98 protected files)
python -B scripts/rev6/check_rev6_artifacts.py

# 4. Verify PRD and ML4PS manuscripts (numbers, macros, disclosures, fonts, layout, anonymity)
python -B paper/verify_paper.py
python -B paper_ml4ps/verify_ml4ps.py
```
