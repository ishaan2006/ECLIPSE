# E026 summary (sector rule check)

Labels: CEmu-standin-rom for measured refusals, host-int for the model.

## E025 reproduced by the sector model

| order | accepted files | refused file bytes | overhead bytes that reproduce it |
|---|---|---|---|
| name_order | 52 (2075120 bytes) | 55808 | all of 0 to 199 (no extra overhead needed: .8xv sizes include the header) |
| ascending_size | 54 (1557724 bytes) | 43600 | all of 0 to 199 (no extra overhead needed: .8xv sizes include the header) |

## E026 series (measured)

| series | file bytes | accepted | predicted by sector rule | predicted by total rule |
|---|---|---|---|---|
| A_33872_bytes | 33948 | 42 | 42 | 81 |
| B_16976_bytes | 17052 | 126 | 126 | 161 |

## The 82-AppVar mix under the sector model (host-int, model only)

- Files: 83, total file bytes 3149292 (the archive holds 42 sectors).
- Next-fit sectors needed in name order: 66 (limit 42).
- Raw bytes alone exceed the limit (2752512 bytes): the mix cannot be loaded
  as it is. P4-T11.5.2 must choose a smaller INT8 set.

