# E033 Stage 3 student distillation plus QAT summary

- Device: `mps` (`[host]`)
- Parameters: `4,405,760` (`[host]`)
- Iterations: `300` (batch size `16`)
- Initial bot-token loss (E032 warm-start): `1.5920` nats (`[host]`)
- Best distilled QAT bot-token loss: `1.3797` nats (`[host]`)
- Story validation loss: `4.1567` nats (`[host]`)
- Free-running `<end>` rate within 45 tokens: `0.9111` (`[host]`)
- Free-running 4-gram repetition rate: `0.0889` (`[host]`)
- Name recall rate: `0.9167` (`[host]`)
- `<calc>` syntax valid rate: `0.0000` (`[host]`)
- `<calc>` answer accuracy: `0.0000` (`[host]`)
- STE mode mean words/reply: `9.62`, words/sentence: `6.02` (`[host]`)
- Normal mode mean words/reply: `13.00`, words/sentence: `7.00` (`[host]`)

| Iteration | Train total loss `[host]` | Train CE `[host]` | Train KL `[host]` | Held-out bot loss `[host]` | Story val loss `[host]` | Shifts frozen | Elapsed (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 0 | 1.5920 | 1.5920 | 0.0000 | 1.5920 | 4.0999 | 0 | 3.71 |
| 60 | 0.6592 | 0.7256 | 0.5928 | 1.6489 | 4.4310 | 0 | 24.40 |
| 120 | 0.5039 | 0.5587 | 0.4491 | 1.5516 | 4.3881 | 0 | 44.87 |
| 180 | 0.3454 | 0.3911 | 0.2997 | 1.4605 | 4.2888 | 1 | 64.96 |
| 240 | 0.2334 | 0.2537 | 0.2131 | 1.3985 | 4.1793 | 1 | 85.16 |
| 300 | 0.1501 | 0.1669 | 0.1333 | 1.3797 | 4.1567 | 1 | 105.38 |
