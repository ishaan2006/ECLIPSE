# X28 hypothesis [host]
Question: is early exit safe? Skip the FFN of layers 4 and 5 (zero-indexed, the last two) only at positions at or after the prompt length (reply tokens); prompt positions stay native.
Prediction: score is at most 56/133 (early exit is NOT safe).
Falsified if the score is 66/133 or more (loses 10 rows or fewer).
