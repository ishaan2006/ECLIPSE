# S3-T12 mock chat interface

- Result label: `[CEmu-standin-rom]`; no physical-device result.
- Program: `calc/stage3_chat_ui/bin/S3CHAT.8xp`, CEdev 19.1.0.
- The screen provides bounded keypad text input, a 26-key alpha-lock mapping, backspace, Enter submission, and four controls: normal style, STE style, shorter, and more detail. The mock response is a fixed `HELLO.` sequence. Transcript buffer is bounded and rendered on the calculator text screen.
- Scripted input is loaded from the archived `CHATKEY` AppVar (`h`, `i`, Enter), then passed through the same submit path. The CEmu result block reports `text_bytes=13`, `text_fnv1a32=3072086593`, `scripted=1`; host expected transcript `U:HI|B:HELLO.` has length 13 and the same FNV-1a hash.
- Verification: scripted L2 CEmu result matched the host transcript expectation. AppVar generator: `calc/stage3_chat_ui/make_scripted_keys.py`.
