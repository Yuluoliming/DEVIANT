# verify_ml4ps.py: PASS

2027-01-01 03:16:48, 8 pages, body 4 pages, 396 number keys.

| Check | Result | Details |
|---|---|---|
| 1a body on at most four pages | PASS | body_pages = 4; last_body_float_on_page = 4; total_pages = 8 |
| 1b order: body, references, statements, appendix | PASS | references_from = 5; appendix_from = 6; appendix_to = 8 |
| 1c text block 5.5 in x 9.0 in, 10 pt | PASS |  |
| 2a numbers.tex equals the regeneration from the frozen sources | PASS | keys = 21074; rev1_keys = 4354; rev2_keys = 4517; rev3_keys = 2420; rev4_keys = 2249; rev5_keys = 555; rev6_keys = 1088; rev6f_keys = 395; rev7f_keys = 602; rev8f_keys = 418; rev9f_keys = 552 |
| 2b every number key exists and is used in the long paper | PASS | used = 396 |
| 2c no hand-written result number | PASS |  |
| 2d configuration and literature numbers all occur in the long paper | PASS | n_cfg = 86 |
| 2e every decimal number in main.pdf has a source | PASS | decimals = 275 |
| 3 mandatory disclosures in the body, marker and statement | PASS | required = 12; all_items_present = [2, 5, 6, 9, 10, 11, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30] |
| 4a wording blacklist, main.tex | PASS | patterns = 25 |
| 4b wording blacklist, text of main.pdf (reference list excluded) | PASS |  |
| 4c superseded early headline not used | PASS |  |
| 4d independence of CMS and CERN, long version, camera-ready metadata | PASS | required_meta = 5 |
| 5a citations in ../paper/references.bib; the list holds the cited entries only | PASS | cited = 26 |
| 5b no undefined or multiple reference | PASS | refs = 9 |
| 5c every figure and table is referred to | PASS | figures = 3; tables = 4 |
| 5d bibtex without warnings or errors | PASS |  |
| 6a no overfull box, no underfull box of badness 10000 | PASS | overfull = 0; underfull_10000 = 0 |
| 6b fonts embedded, no Type 3 font, no font warning | PASS | fonts = 17 |
| 6c main.pdf is newer than all its inputs | PASS |  |
| 6d figures are included at their natural width of 5.5 in | PASS |  |
| 7 figures equal the frozen v3 data (1e-12), record belongs to the files | PASS | figures = 3; orig_figures = 0; elements = 6190; smallest_type_pt = 7.5 |
| 8a frozen SHA256 | PASS | freeze_log = 24; code = 176; deliverables = 7 |
| 8b files of paper/ unchanged since the recorded state (prd_sha256.txt) | PASS | files = 90 |
| 9 anonymous version: complete, at most four body pages, nothing that identifies the author | PASS | body_pages = 4 |
