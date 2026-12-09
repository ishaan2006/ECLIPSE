# S3-T12 scripted interface hypothesis

[host] Hypothesis: raw keypad scan codes can be mapped to a bounded input buffer, submitted to a fixed mock reply, rendered in the visible OS text screen, and hashed to a host-computed expectation. A scripted `CHATKEY` AppVar containing `h`, `i`, Enter should produce the transcript `U:HI|B:HELLO.` and its exact byte length/hash in the CEmu result. Falsifier: any mismatch, input overflow, or missing AppVar failure not reported as fatal.
