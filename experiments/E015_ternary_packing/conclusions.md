# E015 conclusions

Measured on the 42 ternary matrices of the E016 student (3,932,160 codes), host-CPU:

| Packing | Bytes | Bits per code |
| --- | --- | --- |
| 2-bit slots | 983,040 | 2.000 |
| 5 trits per byte | 786,444 | 1.600 (padding included) |

- Prediction 1 holds: the ratio is 0.80001, inside the 0.79 to 0.81 band.
- Prediction 2 holds: both packings round-trip exactly on every matrix (per_matrix.csv).
- Prediction 3 is not tested. Decoding 5 trits per byte needs repeated division by 3 on the calculator, which costs
  more instructions than the 2-bit shift-and-mask. The size saving is 196,596 bytes for the whole student, about
  0.19 MB. Whether that is worth the decode time is open until a calculator or CEmu timing exists.

Consequence for P5-T01: the 2-bit slots are the first target because their decode is a shift and mask. The
5-trit form stays a size option.
