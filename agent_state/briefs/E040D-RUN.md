# E040D-RUN (plan section 4 E040d; section 2 source 12)
Goal: optimizer swap, one at a time with the same schedule: Muon (2D weights only), then M3. Watch the INT8 clamp count (F80). Plan prediction: neutral; kill: any clamp or loss limit breach. Run Muon first; M3 only if Muon is not killed.
Tools: F79 optimizer comparison panel, F80 clamp tracker. Keep rule as before. Acceptance: experiments/E040d/ results and verdict; make -C tests fast passes. needs_gpu=1.
