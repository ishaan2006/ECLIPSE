# Third party versions

| item | version / commit | sha256 or note | date |
| --- | --- | --- | --- |
| karpathy/llama2.c | 350e04fe35433e6d2941dce5a1f53308f87058eb | cloned to third_party/llama2.c (gitignored) | 2026-11-10 |
| stories260K.bin | HF karpathy/tinyllamas | b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696 | 2026-11-10 |
| stories260K.pt | HF karpathy/tinyllamas | eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1 | 2026-11-10 |
| tok512.bin | HF karpathy/tinyllamas | 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312 | 2026-11-10 |
| CE toolchain | v15.0 (not installed yet) | release assets include CEdev-macOS-arm.dmg and cemu-autotester in CEdev/bin | 2026-11-10 |
| CEdev-macOS-arm.dmg | v15.0 | 3cc6cbe542ca851f8c9f55fbfc0add512b1b8e05853e33e3bbf1de9951f9d30e | 2026-11-10 |
| CEmu-v2.0_macOS_Qt6_arm.dmg | v2.0 | e554ca753f263b2ebba75d36c1e724b5a31b35a24c19bd004c70c59b8135abc8 | 2026-11-10 |
| TIConnectCE-6.0.4.688.dmg | 6.0.4.688 | 3412d77aace33a6ef7f520a8013797fe1d509c1bdcfd24c149459a165c2cc360 | 2026-11-10 |
| Inequalz_CE_5.1.0.0110.8ek | 5.1.0.0110 | 1899cf87281941bde537c184a92dd9435ff0aff7bca0899da25c654ed4d9fdca | 2026-11-10 |
| arTIfiCE_v3_CE.zip | v3 | 0c435833f087545b980ee7f490531638ea700b5b704f9c112a380e73c1b23cf8; contains arTIfiCE.8xp, INEQUVAR.8xv | 2026-11-10 |
| CE toolchain installed | v15.0 at ~/TIG1/CEdev (clang 19.1.0, CE-Programming fork) | `cedev-config --version` = v15.0; `ez80-clang --version` = clang 19.1.0; hello_world builds `DEMO.8xp` (535 bytes) | 2026-11-10 |
| CEmu source | 430510c539cce0886b60fd51c8ff1b8d0709c2f9 in third_party/CEmu (gitignored) | `git clone --depth 1`; patch `tools/eclipse_cemu_runner/patches/0001-headless-dump-ram.patch` applied by build_cemu_headless.sh | 2026-11-10 |
| CEmu.app | installed at /Applications/CEmu.app (human) | not used for runs; headless build used instead | 2026-11-10 |

## MNIST (P2-T01), public IDX files from ossci-datasets.s3.amazonaws.com/mnist/
Downloaded 2026-11-10 into datasets/mnist_raw/ (gitignored). SHA-256 of the gzip files:
- train-images-idx3-ubyte.gz 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
- train-labels-idx1-ubyte.gz 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
- t10k-images-idx3-ubyte.gz 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
- t10k-labels-idx1-ubyte.gz f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6

## TinyStories (P4-T04, Stage 2 data)

- Source: Hugging Face `roneneldan/TinyStories`, files `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt`, downloaded 2026-11-10 with huggingface_hub 2.4.0.
- License: CDLA-Sharing-1.0 (from the dataset card).
- SHA-256 train: `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`
- SHA-256 valid: `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`
- Tokenizer: SentencePiece 0.2.3 (pinned in requirements.txt), BPE, vocabulary 1024, identity normalization. Model SHA-256 in `datasets/tinystories_vocab1024/manifest.json`.
