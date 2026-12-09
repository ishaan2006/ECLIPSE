# X30 conclusions [host]

Data: 124 scored rows of 133 (9 with no integer result), 112 digit mismatches, both record sources identical.

1. Result length: recorded row accuracy is 27/50 (54.0%) for gold results of 1-2 digits and 47/74 (63.5%) for 3+ digits. Hypothesis 1 predicted 3+ digits worse by at least 10 points; it is **wrong** (the direction is reversed, +9.5 points for longer results). Per length: 1 digit 12/17, 2 digits 15/33, 3 digits 14/22, 4 digits 14/29, 5 digits 11/14, 6 digits 8/9. Two-digit results are the weakest; small cells, so no strong claim.
2. Confusion: the top off-diagonal pair is `1->none` with 12 of 112 mismatches (10.7%), below the 25% bound. Hypothesis 2 holds: errors are diffuse. Note `->none` entries come from 41 rows where the produced result has fewer digits than the gold.
3. Position: mismatches at the leftmost gold digit 42, at the rightmost (units) digit 31. Hypothesis 3 (rightmost more frequent) is **wrong**. Digit accuracy from the right: pos0 93/124, pos1 70/107, pos2 51/74, pos3 36/52, pos4 19/23, pos5 8/9. Part of the leftmost excess is length mismatch: a shorter produced result makes the gold's leading digit "none".

Caveat: confusion is on right-aligned digits of the evaluated result, so a wrong operand shifts many digits at once; this is digit-level description, not a causal account.
