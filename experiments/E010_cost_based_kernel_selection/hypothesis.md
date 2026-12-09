# E010 hypothesis: cost-based kernel selection vs the best fixed kernel (written before the analysis runs)

Question: does choosing a kernel from the compiler's cost model beat the best single fixed kernel on the MNIST MLP
(256-64-64-10), in total cycles per inference?

Inputs: the measured kernel rungs of E006 ([CEmu-standin-rom]): plain C 13,485,088; zero-point C 13,158,190;
MLT assembly 2,961,364 cycles. The cost model (compiler/estimate_kernel_cycles.py) predicts ONLY the plain C kernel.

Prediction 1: a selector that uses only the model's predictions picks plain C. It is therefore at least 4 times
slower than the best measured fixed kernel (MLT). Falsified if the selected kernel's measured cycles are below
2,961,364 x 1.5.
Prediction 2: the model's prediction for plain C on the MNIST MLP is within 2 % of the E006 measurement
(13,590,688 predicted against 13,485,088 measured). Falsified above 2 %.
Prediction 3: cost-based selection does NOT beat the best fixed kernel on total cycles, so the G4 criterion
"compiler output beats the best fixed format on at least one objective" is not met on cycles.

Falsifying numbers: see the three predictions above. Labels: CEmu-standin-rom for measurements, model for predictions.
