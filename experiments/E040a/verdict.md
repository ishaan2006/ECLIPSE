# E040a verdict: reject

Gate: fail; b=7 [host], c=11 [host], net=-4 [host], p=0.8810577392578125 [host].

Drift guard checks: {'45_token_loss': 'pass', 'story_loss': 'pass', 'syntax_rate': 'fail'}. This syntax check uses the 133 selection rows [host]; O47 prohibits reading the protected 150-row eval for this experiment.

Only lambda=0.5 was run. No 150-row eval records were accessed.

F80 observed nonzero proven pre-clamp overflow counts at all six candidate checkpoints [host]; this is a monitor warning. O32 checked one real training bot row [host] and found zero mask violations. O40 is a deterministic replay diagnostic only and does not estimate training-seed variance.
