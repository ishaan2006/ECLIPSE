# E040b verdict: drop

All measurements below are [host]. The aligned aTTT token-weight arm ran 300 iterations with n=3, floor 0.2, at 0.25x E036 learning rate, frozen shifts, and constrained shipped selection every 50 steps on 133 rows.

The best aligned-treatment checkpoint was the iteration 0 incumbent, 111/133 correct [host]. Its paired gate against E039 was b=0, c=0, net=0, p=1.0, so it fails the required net gain >=5 and p<0.1. Trained treatment checkpoints scored 103–110/133 [host].

The size-matched shuffled control also ran 300 iterations. It peaked at 115/133 at step 250 [host]. Versus E039 it had b=8, c=4, net=4, p=0.193848; it failed the gate. The control did better than the aligned treatment on selection (paired control b=8, c=4, net=4, p=0.193848), which does not support the proposed n-gram alignment mechanism.

The selected treatment weights are tensor-equal to E039. Their 45-token loss was 3.7819699423 [host] (limit 3.858) and story loss was 4.1556575696 [host] (limit 4.239). E039's syntax drift guard and overfit monitor passes are inherited because the selected weights are unchanged; E040b did not read the probe split or 150-row eval. The control was not a final candidate because it failed the selection gate, so it received no protected split audit.

Conclusion: drop E040b token damping. The shuffled control did not pass the selection gate, and its selection score exceeded the aligned treatment. The separate TTT-Discover bucket-weight arm was not run.
