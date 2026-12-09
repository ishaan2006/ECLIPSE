# E015 hypothesis: 5 trits per byte vs 2-bit slots for the ternary g128 student (written before measuring)

Question: how many bytes do the ternary weights of the Stage 2 student take in each packing, and does each packing
round-trip exactly on the real student codes?

Prediction 1: 5-trits-per-byte stores the same codes in 80 % of the bytes of 2-bit slots (1.6 bits per weight against
2.0 bits per weight), up to padding of at most 4 codes per matrix. Falsified if the total ratio is outside 0.79 to 0.81.

Prediction 2: both packings round-trip exactly (unpack(pack(codes)) == codes) for every ternary matrix of the student.
Falsified by any mismatch.

Prediction 3: 5-trit packing needs a base-3 decode (divide by 3, five times per byte) and so costs more CPU on the
calculator. This is NOT measured here. It stays an open question until a calculator or CEmu timing exists.

Falsifying number: a ratio outside 0.79 to 0.81, or any round-trip mismatch.
Source of codes: build/E016/none/student.pt (ternary g128, no rotation), through the exporter's quantizer.
Label: host-CPU.
