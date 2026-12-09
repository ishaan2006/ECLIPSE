# E025 hypothesis: archive capacity the emulator accepts for the E024 mix (committed before the run)

Question: P4-T11.4.3 found that CEmu refuses `send-file archive` for the 31-matrix mix (3,142,728 payload bytes, 83 AppVars)
at ECI331 after 2,130,928 bytes in name order. E001 measured free archive at launch as 2,751,866 bytes (emulator build).
Is the refusal caused by the total size (the mix does not fit), or by the send order (fragmentation of archive sectors)?

Prediction 1 (order): the same 83 files sent in ASCENDING size order are all accepted, total at least 2,700,000 bytes.
Prediction 2 (capacity): the first refusal in ascending order happens above 2,600,000 cumulative bytes.
Prediction 3 (name order): the refusal in name order reproduces (refusal at a cumulative total below 2,300,000 bytes).

Falsified if: ascending order is refused below 2,400,000 bytes (then the capacity is far below the E001 figure), or
name order is accepted to 3,142,728 bytes (then the earlier refusal was not about space).
Labels: CEmu-standin-rom. Measurement: send-file only, no program run.
