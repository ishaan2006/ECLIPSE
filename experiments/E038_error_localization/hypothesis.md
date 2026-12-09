# E038 hypothesis [host]

Before measurement, on the 133-row fixed selection split:

- The student repeats `</calc>` in under 5% of selection replies in all three decode modes. Falsified if the rate is at least 5% in any mode.
- The digit-error direction is not localized: split-half cosine is below 0.7 or the top two layers hold below 50% of the sum of layer direction norms. Falsified if both stability and concentration pass.
- On wrong digit positions, layer-3 attention hits the matching prompt digit at least 20 percentage points less often than on right positions. Falsified if the gap is under 20 points.

No training, weight edits, or use of the 150-row arithmetic evaluation set is permitted in E038.
