# S3-KERNEL-OE hypothesis

Starting from ec999eb, five Codex GPT-6.2-Sol OpenEvolve mutations per target will produce at least one bit-exact candidate per target that cuts median emulated kernel timing by at least 5% against that target's seed. For each target, a best valid timing above 95% of seed falsifies its prediction. Any output mismatch disqualifies the candidate. Each search starts from the same source commit, with surrounding kernel and archive-loader code available to mutate.
