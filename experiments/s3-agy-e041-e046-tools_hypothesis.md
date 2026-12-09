# s3-agy-e041-e046-tools hypothesis

- [v2] R70/F70 preview: assigning explicit operand slots can shorten repeated prompt references while preserving the parsed expression and value. Falsify with a hand-checked resolvable row whose rewritten expression/value differs or whose all-in token cost is not reported.
- [mine] R71/F71 stats: exact training-snapshot token counts plus conservative exclusions can identify the least-used eligible pieces without proposing control, reserved, or byte-fallback pieces. Falsify with a fixture whose counts/ranking differ from hand counts or an excluded ID is proposed.
- [paper: 11] R72/F72 ceiling: oracle-key delta-rule memory can retrieve a hand-written key/value pair, while collisions and update order are explicit. Falsify with a toy retrieval mismatch or a cycle estimate presented as measured/deployable.

Scope: diagnostics only. No model changes, E041/E046 runs, kernel work, probe-split access, or eval access. F70 has no exact feature spec by name in FEATURES.json; implementation follows the matching R70 spec in FFN_OBSERVATORY.md.
