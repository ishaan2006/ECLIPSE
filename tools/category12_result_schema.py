"""Standard frozen result schema for Category 1 & 2 campaign.

Every lane must format individual experiment arm results according to this minimum interface.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExampleResult:
    input_id: str                      # Unique identifier or row index for the input
    prompt_text: str | None         # Raw prompt text (if permitted, never private conversation)
    gold_result: str                   # Ground truth / reference result
    model_output: str                  # Raw generated output or program
    decode_mode: str                   # e.g. "int8_numbers_whole_keep929", "search_k4", etc.
    correct: bool                      # Semantic / numerical correctness
    error_type: str | None          # None, "syntax_error", "timeout", "wrong_value", "calc_overflow", etc.
    timing_domain: str                 # "host_wall", "emulator_ticks", "device_cycles"
    elapsed_time: float                # Measured duration in the declared timing domain
    metadata: dict[str, Any]           # Custom lane metrics (memory, branch count, cache hits, etc.)


@dataclass
class ArmResultSummary:
    experiment_id: str                 # e.g. "D002"
    arm_id: str                        # e.g. "operand_length_variation"
    seed: int                          # Random seed
    attempt: int                       # Attempt index (starts at 1)
    status: str                        # "completed", "falsified", "failed", "infeasible"
    verification_domain: str           # "[host]", "[host-int]", "[CEmu-standin-rom]"
    primary_metric_name: str           # e.g. "answer_accuracy"
    primary_metric_value: float        # Numeric value
    total_examples: int                # Count of evaluated examples
    correct_examples: int              # Count of correct examples
    elapsed_seconds: float             # Total wall time
    config_hash: str                   # sha256 of the arm config
    checkpoint_hash: str | None     # sha256 of the model weights if applicable
    details: dict[str, Any]            # Aggregate breakdown metrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
