# E040a error-gated loss

Run: lambda=0.5 [host], 300 iterations [host], 0.25x E036 schedule [host], mps [host].

Best scheduled checkpoint: iteration 250 [host], selection 107/133 [host], versus incumbent 111/133 [host]. Paired gate: b=7 [host], c=11 [host], net=-4 [host], one-sided p=0.8810577392578125 [host], status=fail.

Drift metrics: 45-token loss 3.4243682534199587 [host], story loss 3.9284032384554544 [host], syntax 0.9774 over the 133 selection rows [host]. Checks: {'45_token_loss': 'pass', 'story_loss': 'pass', 'syntax_rate': 'fail'}.

O35 uses F52 monitor-only probe reads; O40 repeated deterministic evaluations report replay noise only and do not estimate training-seed variance. F80 clamp tracker and O32 loss-mask check are in the JSON artifacts. The protected 150-row eval was not read.

F80 measured nonzero proven pre-clamp overflow counts at each candidate checkpoint; see `clamp_tracker.json`. This is a monitor warning and is consistent with the reject verdict. O32 checked one real training bot row [host] (13 target tokens, one injected result span, zero violations). The O40 diagnostic is deterministic replay noise only, not a training-seed variance estimate.
