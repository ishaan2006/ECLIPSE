# X30: digit confusion and accuracy by digit position and number length

Written before analysis. Source: O1 shipped_runtime_injection records (main), raw_no_injection records (second source), 133 selection rows [host]. Verdict fields used as recorded.

Predictions:
1. Rows whose gold result has 3 or more digits are less often correct than rows with 1-2 digit results, by at least 10 percentage points. Falsified if the gap is under 10 points or reversed.
2. Among wrong expressions, errors are diffuse: the most frequent off-diagonal expected-to-produced digit pair accounts for under 25% of all digit mismatches. Falsified if one pair is 25% or more.
3. Digit mismatches are more frequent at the rightmost digit than at the leftmost digit (positions counted from the right). Falsified if leftmost-digit mismatches are greater than or equal to rightmost.
