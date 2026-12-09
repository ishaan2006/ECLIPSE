# F63 copy-source aligner hypothesis

Hypothesis [mine]: for approved calculator prompt templates, each expression digit maps to all exact whole-number prompt source spans; reordered and repeated values retain correct source identity or explicit ambiguity, while derived values never receive an invented source.

Falsifier: character offsets fail to locate the original prompt digits, shared prefixes match incorrectly, repeated values choose arbitrarily, or constants/derived/absent values receive a prompt source. Token offsets must be explicitly marked unavailable without a tokenizer adapter.

Acceptance uses synthetic prompts only; no probe rows are read.
