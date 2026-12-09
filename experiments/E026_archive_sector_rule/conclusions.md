# E026 conclusions (CEmu-standin-rom)

Result (results.csv, send-file archive, one 1 s slice after each send, fresh session per series):
- Series A (33,948-byte .8xv files): 42 accepted, refused at file 43.
- Series B (17,052-byte .8xv files): 126 accepted, refused at file 127.

Hypothesis outcome (hypothesis.md):
- Sector rule predicted 42 and 126: both hold exactly.
- Total rule predicted 81 and about 162 (161 with file bytes): falsified (the measured counts are far below).
- Falsification clause "series A accepts 60 or more" and "series B accepts all 140": neither met.
- Note: the table in summary.md uses file bytes for the total-rule prediction (161). The hypothesis text used payload bytes
  (162). Both are above 140, so the verdict does not change.

Consequences:
- The archive is 42 usable 64 KB sectors in this stand-in ROM, and each .8xv must fit inside one sector.
- E025 is reproduced by the same model in both orders (summary.md). Its 2.75 MB "free" figure is not a load budget.
- The 83-file INT8 mix needs 66 sectors in name order (model, host-int). It cannot load. P4-T11.5.2 must choose a set
  that packs into 42 sectors.
- Not tested: first-fit placement, sector reuse after deletes, and the device (OS 5.8.5). See docs/cemu_archive_packing.md.
