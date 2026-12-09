# E006 rungs 1 to 3 summary ([CEmu-standin-rom], 31 timed inferences per run, 3 runs each)

| rung | median cycles per inference | runs (min to max) | bit-exact on 1000 images |
| --- | --- | --- | --- |
| 1 plain C (MLPINF) | 13485088 | 13485088 to 13485088 | yes |
| 2 zero point (MLPZINF) | 13158190 | 13158190 to 13158190 | yes |
| 3 MLT assembly (MLPMINF) | 2961364 | 2961364 to 2961364 | yes |

Saving of rung 2 over rung 1: 2.42 % (hypothesis threshold 5 %, falsified).
Speed-up of rung 3 over rung 2: 4.44 x (hypothesis band 4 x to 10 x).
