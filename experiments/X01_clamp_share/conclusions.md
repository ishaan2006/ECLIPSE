# X01 conclusions [host]

Hypothesis (under 10% of firings at code 255) was WRONG. 1,058,143 of 1,075,392 firings (98.40%) sit at code 255
(3.984375). By layer: 90.38%, 99.9994%, then 100% in layers 2 to 5. Every token fires exactly 32 neurons per layer
(179,232 = 5,601 x 32). The independent saturation counter (pre-clamp code above 255) is 1,058,062, within 81 of the
at-maximum count (81 values land exactly on 255 without exceeding it), so the figure is not an artefact of the
boundary definition. At-maximum is boundary_count minus zero_count; see docs/ffn_observatory/X00b_run_stats_report.md.
Caveat: teacher-forced pass over 133 selection rows, not generation. The size of the overshoot above 255 is not measured
(per-position trace capture is not built).
