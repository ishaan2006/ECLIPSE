"""Run lifecycle and prompt observation actions exposed to the GUI."""

from __future__ import annotations

from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    ResultParser,
    ResultRenderer,
    ResultSpec,
    RuntimeClass,
    SideEffectClass,
)
from tools.ffn_observatory.gui.registry import (
    NavigationCategory as Category,
)
from tools.ffn_observatory.gui.registry import (
    ParameterDefinition as Param,
)
from tools.ffn_observatory.gui.registry import (
    ParameterKind as Kind,
)

RUNS = Category.RUNS
WRITE = SideEffectClass.WRITES_BUILD_DIR
READ = SideEffectClass.READ_ONLY
LONG = SideEffectClass.LONG_COMPUTE
SECONDS = RuntimeClass.SECONDS
MINUTES = RuntimeClass.MINUTES


def path(name: str, flag: str, label: str, *, output: bool = False, run: bool = False,
         required: bool = True, default: str | None = None, advanced: bool = False) -> Param:
    kind = Kind.RUN_DIRECTORY if run else (Kind.NEW_OUTPUT_PATH_IN_BUILD if output else Kind.EXISTING_PATH_IN_REPO)
    return Param(name, label, kind, cli_flag=flag, required=required, default=default, advanced=advanced)


ACTIONS: tuple[ActionDefinition, ...] = (
    ActionDefinition("runs.fixture", "Build offline fixture", RUNS, "Quickstart", "Create synthetic config, checkpoints, inputs, and provenance in a new build directory.",
        ("-m", "tools.ffn_observatory.quickstart_fixture"),
        (path("output_directory", "--output-directory", "New fixture directory", output=True),), WRITE, MINUTES,
        ResultSpec(ResultRenderer.JSON, ResultParser.TEXT_LINES), ("cli:tools.ffn_observatory.quickstart_fixture",),
        confirmation_text="Writes fixture files and two synthetic checkpoints under the selected new build directory. Runtime: about seconds."),
    ActionDefinition("runs.collect", "Collect run", RUNS, "Collection", "Run the Stage 3 adapter over explicit inputs and persist a run.",
        ("-m", "tools.ffn_observatory", "collect"),
        (Param("adapter", "Adapter", Kind.ENUM, "--adapter", required=True, choices=("stage3-sequence",)),
         path("config", "--config", "Config"), path("checkpoint", "--checkpoint", "Checkpoint"),
         path("input", "--input", "Input JSONL"), path("output", "--output", "New run directory", output=True),
         Param("device", "Device", Kind.TEXT, "--device", default="cpu"),
         Param("epsilon", "Epsilon", Kind.NUMBER, "--epsilon", default=0.0, minimum=0),
         Param("batch_size", "Batch size", Kind.INTEGER, "--batch-size", default=8, minimum=1),
         Param("max_samples", "Maximum samples", Kind.INTEGER, "--max-samples", required=False, advanced=True, minimum=1),
         Param("max_tokens", "Maximum tokens", Kind.INTEGER, "--max-tokens", required=False, advanced=True, minimum=1),
         Param("pad_token_id", "Pad token ID", Kind.INTEGER, "--pad-token-id", default=0, advanced=True, minimum=0),
         path("input_provenance", "--input-provenance", "Input provenance"),
         path("parent_run", "--parent-run", "Parent run", run=True, required=False, advanced=True)),
        LONG, MINUTES, ResultSpec(ResultRenderer.RUN_LINK, ResultParser.TEXT_LINES, run_directory_parameter_name="output"),
        ("cli:tools.ffn_observatory:collect",), confirmation_text="Writes a new run directory under build/ffn_observatory. Runtime: minutes, depending on model and input size."),
    ActionDefinition("runs.inspect", "Inspect bank", RUNS, "Analysis", "Show per-neuron statistics for a bank in a saved run.",
        ("-m", "tools.ffn_observatory", "inspect"),
        (path("run", "--run", "Saved run", run=True), Param("bank", "Bank identifier", Kind.BANK_IDENTIFIER, "--bank", required=True),
         Param("limit", "Neuron limit", Kind.INTEGER, "--limit", default=32, minimum=0)), READ, SECONDS,
        ResultSpec(ResultRenderer.TABLE, ResultParser.TEXT_LINES), ("cli:tools.ffn_observatory:inspect",)),
    ActionDefinition("runs.verify", "Verify run", RUNS, "Analysis", "Check persisted invariants of a saved run.",
        ("-m", "tools.ffn_observatory", "verify"), (path("run", "--run", "Saved run", run=True),), READ, SECONDS,
        ResultSpec(ResultRenderer.TEXT, ResultParser.TEXT_LINES), ("cli:tools.ffn_observatory:verify",)),
    ActionDefinition("runs.export", "Export CSV", RUNS, "Export", "Write every neuron of every bank to a CSV file.",
        ("-m", "tools.ffn_observatory", "export"), (path("run", "--run", "Saved run", run=True),
         Param("format", "Format", Kind.ENUM, "--format", required=True, choices=("csv",)),
         path("output", "--output", "New CSV path", output=True)), WRITE, SECONDS,
        ResultSpec(ResultRenderer.DOWNLOAD, ResultParser.CSV_OUTPUT_FILE, result_file_parameter_name="output"), ("cli:tools.ffn_observatory:export",)),
    ActionDefinition("runs.compare", "Compare runs", RUNS, "Analysis", "Compare two saved runs bank by bank.",
        ("-m", "tools.ffn_observatory", "compare"), (path("left", "--left", "Left run", run=True),
         path("right", "--right", "Right run", run=True)), READ, SECONDS,
        ResultSpec(ResultRenderer.JSON, ResultParser.TEXT_LINES), ("cli:tools.ffn_observatory:compare",)),
    ActionDefinition("runs.bundle_create", "Create bundle", RUNS, "Bundles", "Bundle a saved run into a new ZIP or directory.",
        ("-m", "tools.ffn_observatory", "bundle", "create"), (path("run", "--run", "Saved run", run=True),
         path("output", "--output", "New bundle path", output=True)), WRITE, SECONDS,
        ResultSpec(ResultRenderer.DOWNLOAD, ResultParser.TEXT_LINES, result_file_parameter_name="output"), ("cli:tools.ffn_observatory:bundle.create",)),
    ActionDefinition("runs.bundle_validate", "Validate bundle", RUNS, "Bundles", "Validate bundle schema, members, and hashes.",
        ("-m", "tools.ffn_observatory", "bundle", "validate"), (path("bundle", "--bundle", "Bundle"),), READ, SECONDS,
        ResultSpec(), ("cli:tools.ffn_observatory:bundle.validate",)),
    ActionDefinition("runs.bundle_unpack", "Unpack bundle", RUNS, "Bundles", "Validate and extract a bundle into a new directory.",
        ("-m", "tools.ffn_observatory", "bundle", "unpack"), (path("bundle", "--bundle", "Bundle"),
         path("destination", "--destination", "New destination directory", output=True)), WRITE, SECONDS,
        ResultSpec(ResultRenderer.RUN_LINK), ("cli:tools.ffn_observatory:bundle.unpack",)),
    ActionDefinition("runs.bundle_export", "Export bundle from spec", RUNS, "Bundles", "Export an investigation bundle from a specification.",
        ("-m", "tools.ffn_observatory", "bundle", "export"), (path("spec", "--spec", "Specification JSON"),
         path("output", "--output", "New bundle path", output=True),
         Param("portable", "Include portable databases and assets", Kind.BOOLEAN, "--portable", advanced=True),
         Param("allow_checkpoints", "Allow checkpoints", Kind.BOOLEAN, "--allow-checkpoints", advanced=True),
         Param("allow_raw_text", "Allow raw text", Kind.BOOLEAN, "--allow-raw-text", advanced=True),
         path("explicit_inclusion", "--explicit-inclusion", "Explicit inclusion JSON", required=False, advanced=True)),
        WRITE, SECONDS, ResultSpec(ResultRenderer.DOWNLOAD), ("cli:tools.ffn_observatory:bundle.export",)),
    ActionDefinition("runs.bundle_inspect", "Inspect bundle", RUNS, "Bundles", "Inspect a bundle's verified manifest and assets.",
        ("-m", "tools.ffn_observatory", "bundle", "inspect"), (path("input", "--input", "Bundle"),), READ, SECONDS,
        ResultSpec(), ("cli:tools.ffn_observatory:bundle.inspect",)),
    ActionDefinition("runs.prepare_chat_input", "Prepare chat input", RUNS, "Quickstart", "Encode training conversations with the selected tokenizer.",
        ("-m", "tools.ffn_observatory.prepare_stage3_chat_input"),
        (path("conversations", "--conversations", "Training conversations"), path("tokenizer", "--tokenizer", "Tokenizer"),
         Param("max_seq_len", "Maximum sequence length", Kind.INTEGER, "--max-seq-len", default=128, minimum=1),
         Param("overlong", "Overlong policy", Kind.ENUM, "--overlong", default="skip", choices=("skip", "cut-to-training-window")),
         path("output", "--output", "New tokenized JSONL", output=True)), WRITE, MINUTES,
        ResultSpec(ResultRenderer.JSON), ("cli:tools.ffn_observatory.prepare_stage3_chat_input",)),
    ActionDefinition("runs.validate_checkpoint", "Validate checkpoint", RUNS, "Quickstart", "Validate checkpoint outputs against a saved run.",
        ("-m", "tools.ffn_observatory.validate_trained_checkpoint"),
        (path("config", "--config", "Config"), path("checkpoint", "--checkpoint", "Checkpoint"), path("input", "--input", "Input JSONL"),
         path("run", "--run", "Saved run", run=True), Param("device", "Device", Kind.TEXT, "--device", default="cpu"),
         path("other_run", "--other-run", "Comparison run", run=True, required=False)), READ, MINUTES,
        ResultSpec(), ("cli:tools.ffn_observatory.validate_trained_checkpoint",)),
    ActionDefinition("runs.measure_resources", "Measure resources", RUNS, "Quickstart", "Measure host time and memory for a model and explicit input.",
        ("-m", "tools.ffn_observatory.measure_resources", "measure"),
        (path("config", "--config", "Config"), path("checkpoint", "--checkpoint", "Checkpoint"), path("input", "--input", "Input JSONL"),
         path("input_provenance", "--input-provenance", "Input provenance"), path("work_directory", "--work-directory", "New work directory", output=True),
         Param("repetitions", "Repetitions", Kind.INTEGER, "--repetitions", default=5, minimum=5),
         Param("batch_size", "Batch size", Kind.INTEGER, "--batch-size", default=8, minimum=1),
         Param("devices", "Devices (comma separated)", Kind.TEXT, "--devices", default="cpu,mps"),
         path("output_json", "--output-json", "New JSON report", output=True), path("output_markdown", "--output-markdown", "New Markdown report", output=True)),
        LONG, MINUTES, ResultSpec(ResultRenderer.JSON), ("cli:tools.ffn_observatory.measure_resources:measure",),
        confirmation_text="Writes a work directory and JSON/Markdown reports under build/. Runtime: several minutes per device."),
    ActionDefinition("runs.observe_prompt", "Observe prompt", Category.PROMPT_LAB, "Prompt Lab", "Tokenize a prompt and collect activations from the selected checkpoint.",
        ("-m", "tools.observe_prompt"),
        (Param("prompt", "Prompt", Kind.MULTILINE_TEXT, positional_index=0, required=True),
         path("checkpoint", "--checkpoint", "Checkpoint", default="build/S3-T19b/student_best.pt"),
         path("config", "--config", "Config", default="train/configs/stage3_final.json"),
         Param("serve", "Serve after observation", Kind.BOOLEAN, "--serve", advanced=True),
         Param("port", "Port", Kind.INTEGER, "--port", default=8000, minimum=1, maximum=65535, advanced=True),
         path("out", "--out", "New output directory", output=True, default="build/ffn_observatory/custom-prompt-run")),
        LONG, MINUTES, ResultSpec(ResultRenderer.RUN_LINK, run_directory_parameter_name="out"), ("cli:tools.observe_prompt", "script:observe_prompt.sh"),
        confirmation_text="Writes prompt input and summary under build/ffn_observatory/inputs and a new run directory. Runtime: minutes."),
)
