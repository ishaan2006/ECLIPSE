# X11 conclusions [host]

Verdict: hypothesis (TV(pass, fail) exceeds the shuffled-split maximum in at least one layer) was not falsified, but the evidence is weak. Treat as a lead.

- Reproduction: regenerated replies matched all 133 O1 shipped records exactly; 76 pass, 57 fail.
- Expert-share TV(pass, fail) vs the max of 5 shuffled 76/57 splits: layer 0 0.018 vs 0.024; layer 1 0.017 vs 0.025; layer 2 0.054 vs 0.042 (exceeds); layer 3 0.052 vs 0.032 (exceeds); layer 4 0.024 vs 0.039; layer 5 0.049 vs 0.024 (exceeds). Layers 2, 3, 5 exceed.
- With only 5 shuffles, the chance that one layer's real TV beats the shuffle max is about 1 in 6 under the null, so 3 of 6 layers exceeding is suggestive but not strong. Real differences are small (TV about 0.05).
- Mean activation rate per layer is exactly 0.125 for pass, fail and every shuffle, so it cannot discriminate (the fraction of active neurons looks fixed by construction, apparently the top-k rule); the "activation rate" rule is reported as uninformative, not as a negative finding.
- Silent neurons: 20 (pass run) vs 21 (fail run) of 6144 over 133 rows combined; not different.
- Sequences longer than 128 tokens are left-truncated to the last 128 (same window generation uses); run 1 aborted on a 148-token sequence, run 2 (build/x11_run2) is the reported one.
- Category mix of pass and fail rows was not matched or checked, so any bank difference may reflect row type, not correctness. n=133.
