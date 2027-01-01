# verify_paper.py: PASS

2027-01-01 03:15:17, 37 pages, 1542 number keys (2364 used in main.tex) from 28 frozen files.

| Check | Result | Details |
|---|---|---|
| 1a numbers.tex equals the regeneration from the frozen sources | PASS | keys = 21074; rev1_keys = 4354; rev2_keys = 4517; rev3_keys = 2420; rev4_keys = 2249; rev5_keys = 555; rev6_keys = 1088; rev6f_keys = 395; rev7f_keys = 602; rev8f_keys = 418; rev9f_keys = 552; sources = 28 |
| 1b every number key used in main.tex is defined | PASS | used = 2364 |
| 1c generated values agree with the frozen manifest text | PASS | compared = 102 |
| 2 no hand-written result number in main.tex | PASS |  |
| 3 disclosure markers D1-D30 | PASS | found = 30 |
| 4a wording blacklist, main.tex | PASS | patterns = 25 |
| 4b wording blacklist, text of main.pdf (reference list excluded) | PASS |  |
| 4c superseded headline only in Appendix E | PASS | uses = 3 |
| 5a cite keys all in references.bib | PASS | cited = 91 |
| 5b references.bib entries all cited, no duplicates | PASS | entries = 91 |
| 5c no undefined citation or cross-reference | PASS | refs = 65 |
| 5d every figure and table is referred to in the text | PASS | figures = 13; floats = 36 |
| 6a no serious overfull or underfull box | PASS | overfull = 0; largest_pt = 0.0; underfull_hbox_10000 = 0; underfull_vbox_10000 = 0 |
| 6b bibtex without warnings or errors | PASS |  |
| 6c fonts embedded, no Type 3 font, no font warning (main.pdf and figures) | PASS | fonts = 39; files = 14 |
| 6d main.pdf is newer than all its inputs | PASS |  |
| 7 frozen SHA256 | PASS | freeze_log = 24; code = 176; deliverables = 7 |
| 8 redrawn figures: numerical consistency record | PASS | figures = 13; orig_figures = 6 |
