"""R07 paraphrase sweep: approved wording templates over development rows, with paired arm identities [host].

A template is a versioned wording of one arithmetic operation with {first}, {second} and optional {noun} slots.
Templates are only usable after an approval record binds each template's definition hash to a reviewer. An
unapproved, or edited-after-approval template is refused before any row is rendered.

Each rendered arm keeps the parent row's calc expression, so every wording of one row shares the same gold answer
and the same paired row identity. Scoring hooks are per template; a missing hook or a hook that returns None gives a
null score, never 0.

Semantic checks that every arm must pass:
  - the template operation equals the row operator (operation mismatch is a refusal, not a skip);
  - subtraction keeps a nonnegative result ("how many are left" must make sense);
  - division is exact, so "shared equally" has a whole-number share;
  - the rendered text contains exactly the two operands, no other numbers;
  - the evaluator recomputes the gold answer from the unchanged expression.

Inputs come from the R05 split guard (selection or development roles only, no protected content). Output arms carry
the generated role, so they can never be read back as protected or held-out evaluation rows.

Approvals are not invented here. The catalog below is approved by record (D037); any edit to a definition makes the
record stale and the sweep refuses to run until it is re-approved.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression
from tools.ffn_observatory.research.minimal_pairs import (
    BINARY_EXPRESSION_PATTERN,
    GENERATED_ROLE,
    LITERAL_PATTERN,
    REFUSAL_INAPPLICABLE,
    REFUSAL_PROTECTED_MATCH,
    SourceRow,
    require_generator_inputs_are_development_rows,
    row_content_fingerprint,
)

SWEEP_NAME = "ffn-observatory-r07-paraphrase-sweep"
SWEEP_VERSION = "1"
APPROVAL_RECORD_VERSION = 1
MINIMUM_TEMPLATES = 5
MAXIMUM_TEMPLATES = 10

OPERATION_TO_OPERATOR = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
OPERATOR_TO_OPERATION = {operator: operation for operation, operator in OPERATION_TO_OPERATOR.items()}
_ALLOWED_PLACEHOLDERS = frozenset({"first", "second", "noun"})

REFUSAL_OPERATION_MISMATCH = "operation_mismatch"
REFUSAL_SEMANTIC_PRECONDITION = "semantic_precondition"
REFUSAL_OPERANDS_NOT_PRESERVED = "operands_not_preserved"
REFUSAL_EVALUATOR_REJECTED = "evaluator_rejected"


class TemplateNotApproved(PermissionError):
    """A template is missing an approval, is not approved, or its definition changed after approval."""


@dataclass(frozen=True)
class ParaphraseTemplate:
    template_id: str
    template_version: str
    operation: str
    text_pattern: str
    noun_options: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.template_id or not self.template_version:
            raise ValueError("template_id and template_version must be non-empty")
        if self.operation not in OPERATION_TO_OPERATOR:
            raise ValueError(f"template {self.template_id!r} has unsupported operation {self.operation!r}")
        if re.search(r"\d", self.text_pattern):
            raise ValueError(f"template {self.template_id!r} contains a literal digit; numbers come from slots only")
        fields = [name for _, name, _, _ in string.Formatter().parse(self.text_pattern) if name]
        if (
            sorted(fields.count(name) for name in ("first", "second")) != [1, 1]
            or not set(fields) <= _ALLOWED_PLACEHOLDERS
        ):
            raise ValueError(f"template {self.template_id!r} needs {{first}} and {{second}} exactly once each")
        if "noun" in fields and not self.noun_options:
            raise ValueError(f"template {self.template_id!r} uses {{noun}} but has no noun options")
        if any(re.search(r"\d", option) or not option.strip() for option in self.noun_options):
            raise ValueError(f"template {self.template_id!r} has an empty or numeric noun option")

    def definition_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Seven wordings approved under D037 (delegated swarm-leader authority, 2026-11-13). The approval record is
# docs/ffn_observatory/specs/R07_template_approval.json.
APPROVED_TEMPLATE_CATALOG = (
    ParaphraseTemplate(
        "add_have_and_get",
        "1",
        "add",
        "I have {first} {noun} and get {second} more. How many {noun} do I have now?",
        ("apples", "marbles", "stickers"),
    ),
    ParaphraseTemplate(
        "add_two_boxes",
        "1",
        "add",
        "There are {first} {noun} in one box and {second} {noun} in another box. How many {noun} are there in total?",
        ("pencils", "cookies", "cards"),
    ),
    ParaphraseTemplate(
        "add_two_shelves",
        "1",
        "add",
        "A shop has {first} {noun} on one shelf and {second} {noun} on another shelf. "
        "What is the total number of {noun}?",
        ("books", "mugs", "bottles"),
    ),
    ParaphraseTemplate(
        "subtract_gave_away",
        "1",
        "subtract",
        "I had {first} {noun} and gave away {second}. How many {noun} are left?",
        ("candies", "coins", "balloons"),
    ),
    ParaphraseTemplate(
        "subtract_taken_out",
        "1",
        "subtract",
        "A basket holds {first} {noun}. After {second} {noun} are taken out, how many remain?",
        ("eggs", "lemons", "rolls"),
    ),
    ParaphraseTemplate(
        "multiply_groups",
        "1",
        "multiply",
        "There are {second} bags with {first} {noun} in each bag. How many {noun} are there altogether?",
        ("beads", "crayons", "chips"),
    ),
    ParaphraseTemplate(
        "divide_equal_share",
        "1",
        "divide",
        "{first} {noun} are shared equally among {second} friends. How many {noun} does each friend get?",
        ("stickers", "grapes", "cookies"),
    ),
)


_LOADER_TOKEN = object()


@dataclass(frozen=True)
class ApprovedTemplateSet:
    """Created only by load_approved_templates. run_paraphrase_sweep refuses any other object.

    The loader token guards against accidental construction; it does not stop deliberate bypass of this module.
    """

    templates: tuple[ParaphraseTemplate, ...]
    sweep_version_hash: str
    approval_record_sha256: str
    loader_token: object = field(repr=False, compare=False)


def sweep_version_hash(templates: Sequence[ParaphraseTemplate]) -> str:
    """Changes whenever any template's wording, slots, operation or version changes."""
    payload = {
        "sweep": SWEEP_NAME,
        "sweep_version": SWEEP_VERSION,
        "templates": sorted(
            (template.template_id, template.template_version, template.definition_sha256()) for template in templates
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_approved_templates(templates: Sequence[ParaphraseTemplate], approval_path: Path) -> ApprovedTemplateSet:
    if not MINIMUM_TEMPLATES <= len(templates) <= MAXIMUM_TEMPLATES:
        raise ValueError(f"a sweep needs {MINIMUM_TEMPLATES} to {MAXIMUM_TEMPLATES} templates, got {len(templates)}")
    if len({template.template_id for template in templates}) != len(templates):
        raise ValueError("template ids must be unique")
    approval_file = Path(approval_path)
    if not approval_file.is_file():
        raise TemplateNotApproved("approval record is missing; no template may run without one")
    raw_bytes = approval_file.read_bytes()
    record = json.loads(raw_bytes)
    if record.get("record_version") != APPROVAL_RECORD_VERSION:
        raise TemplateNotApproved(f"unsupported approval record version {record.get('record_version')!r}")
    records_by_template_id: dict[str, dict] = {}
    for entry in record.get("templates", []):
        template_id = entry.get("template_id")
        if template_id in records_by_template_id:
            raise TemplateNotApproved(f"duplicate approval record for {template_id!r}")
        records_by_template_id[template_id] = entry
    problems = []
    for template in templates:
        entry = records_by_template_id.get(template.template_id)
        if entry is None:
            problems.append(f"{template.template_id}: no approval record")
        elif entry.get("status") != "approved":
            problems.append(f"{template.template_id}: status is {entry.get('status')!r}")
        elif entry.get("template_version") != template.template_version:
            problems.append(f"{template.template_id}: approved version differs")
        elif entry.get("definition_sha256") != template.definition_sha256():
            problems.append(f"{template.template_id}: definition changed since approval")
        elif not str(entry.get("reviewer", "")).strip():
            problems.append(f"{template.template_id}: approval has no reviewer")
    if problems:
        raise TemplateNotApproved("; ".join(problems))
    return ApprovedTemplateSet(
        templates=tuple(templates),
        sweep_version_hash=sweep_version_hash(templates),
        approval_record_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        loader_token=_LOADER_TOKEN,
    )


@dataclass(frozen=True)
class ParaphraseArm:
    arm_id: str
    paired_row_identity: str
    source_split_role: str
    split_role: str
    template_id: str
    template_version: str
    template_definition_sha256: str
    sweep_version_hash: str
    seed: int
    noun: str
    user_text: str
    calc_expression: str
    answer_text: str

    def to_record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ParaphraseRefusal:
    paired_row_identity: str
    template_id: str
    template_version: str
    seed: int
    kind: str
    reason: str


@dataclass(frozen=True)
class ParaphraseSweepResult:
    arms: tuple[ParaphraseArm, ...]
    refusals: tuple[ParaphraseRefusal, ...]


def _semantic_precondition_reason(operation: str, first: int, second: int) -> str | None:
    if operation == "subtract" and first - second < 0:
        return "subtraction result would be negative; 'how many are left' does not fit"
    if operation == "divide":
        if second == 0:
            return "division by zero"
        if first % second != 0:
            return "division is not exact; 'shared equally' needs a whole share"
    return None


def _render_arm(
    template: ParaphraseTemplate, row: SourceRow, seed: int, first_text: str, second_text: str
) -> tuple[str, str, str | None]:
    """Returns (noun, user_text, refusal_reason). The noun is chosen by seed so the same seed reproduces the text."""
    chooser = random.Random(f"{seed}|{row.row_id}|{template.template_id}|{template.template_version}")
    noun = chooser.choice(template.noun_options) if template.noun_options else ""
    user_text = template.text_pattern.format(first=first_text, second=second_text, noun=noun)
    if Counter(LITERAL_PATTERN.findall(user_text)) != Counter([first_text, second_text]):
        return noun, user_text, "rendered text does not contain exactly the two operands"
    return noun, user_text, None


def run_paraphrase_sweep(
    rows: Sequence[SourceRow],
    approved: ApprovedTemplateSet,
    *,
    seed: int,
    protected_fingerprints: frozenset[str] = frozenset(),
) -> ParaphraseSweepResult:
    if not isinstance(approved, ApprovedTemplateSet) or approved.loader_token is not _LOADER_TOKEN:
        raise TypeError("run_paraphrase_sweep needs the result of load_approved_templates")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {seed!r}")
    require_generator_inputs_are_development_rows(rows, frozenset(protected_fingerprints))

    arms: list[ParaphraseArm] = []
    refusals: list[ParaphraseRefusal] = []
    for row in rows:
        binary_match = BINARY_EXPRESSION_PATTERN.match(row.calc_expression)
        if binary_match is None:
            for template in approved.templates:
                refusals.append(
                    _refusal(
                        row.row_id, template, seed, REFUSAL_INAPPLICABLE, "expression is not a single binary operation"
                    )
                )
            continue
        first_text, operator, second_text = binary_match.groups()
        try:
            gold_text = str(evaluate_expression(row.calc_expression))
        except (CalcSyntaxError, CalcRangeError) as error:
            raise ValueError(f"source row {row.row_id!r} does not verify: {error}") from error
        operation = OPERATOR_TO_OPERATION[operator]
        for template in approved.templates:
            if template.operation != operation:
                refusals.append(
                    _refusal(
                        row.row_id,
                        template,
                        seed,
                        REFUSAL_INAPPLICABLE,
                        f"template operation {template.operation!r} differs from row operation",
                    )
                )
                continue
            precondition_reason = _semantic_precondition_reason(operation, int(first_text), int(second_text))
            if precondition_reason is not None:
                refusals.append(
                    _refusal(row.row_id, template, seed, REFUSAL_SEMANTIC_PRECONDITION, precondition_reason)
                )
                continue
            noun, user_text, render_reason = _render_arm(template, row, seed, first_text, second_text)
            if render_reason is not None:
                refusals.append(_refusal(row.row_id, template, seed, REFUSAL_OPERANDS_NOT_PRESERVED, render_reason))
                continue
            if row_content_fingerprint(user_text, row.calc_expression) in protected_fingerprints:
                refusals.append(
                    _refusal(
                        row.row_id, template, seed, REFUSAL_PROTECTED_MATCH, "rendered arm matches a protected row"
                    )
                )
                continue
            arms.append(
                ParaphraseArm(
                    arm_id=f"{row.row_id}.{template.template_id}.s{seed}",
                    paired_row_identity=row.row_id,
                    source_split_role=row.split_role,
                    split_role=GENERATED_ROLE,
                    template_id=template.template_id,
                    template_version=template.template_version,
                    template_definition_sha256=template.definition_sha256(),
                    sweep_version_hash=approved.sweep_version_hash,
                    seed=seed,
                    noun=noun,
                    user_text=user_text,
                    calc_expression=row.calc_expression,
                    answer_text=gold_text,
                )
            )
    return ParaphraseSweepResult(arms=tuple(arms), refusals=tuple(refusals))


def _refusal(row_id: str, template: ParaphraseTemplate, seed: int, kind: str, reason: str) -> ParaphraseRefusal:
    return ParaphraseRefusal(
        paired_row_identity=row_id,
        template_id=template.template_id,
        template_version=template.template_version,
        seed=seed,
        kind=kind,
        reason=reason,
    )


ScoringHook = Callable[[ParaphraseArm], float | None]


@dataclass(frozen=True)
class ArmScore:
    arm_id: str
    paired_row_identity: str
    template_id: str
    score: float | None
    status: str


def score_paraphrase_arms(arms: Iterable[ParaphraseArm], hooks: Mapping[str, ScoringHook]) -> tuple[ArmScore, ...]:
    scores = []
    for arm in arms:
        hook = hooks.get(arm.template_id)
        if hook is None:
            status, score = "no_hook", None
        else:
            value = hook(arm)
            if value is None:
                status, score = "hook_returned_none", None
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"scoring hook for {arm.template_id!r} returned a non-finite or non-numeric value")
            else:
                status, score = "scored", float(value)
        scores.append(
            ArmScore(
                arm_id=arm.arm_id,
                paired_row_identity=arm.paired_row_identity,
                template_id=arm.template_id,
                score=score,
                status=status,
            )
        )
    return tuple(scores)


def paired_score_table(scores: Iterable[ArmScore], template_ids: Sequence[str]) -> tuple[dict, ...]:
    """One row per paired row identity. Templates with no arm for that row are null with status missing_arm."""
    by_identity: dict[str, dict[str, ArmScore]] = {}
    for score in scores:
        by_identity.setdefault(score.paired_row_identity, {})[score.template_id] = score
    table = []
    for identity, per_template in by_identity.items():
        statuses = {tid: per_template[tid].status if tid in per_template else "missing_arm" for tid in template_ids}
        values = {tid: per_template[tid].score if tid in per_template else None for tid in template_ids}
        table.append(
            {
                "paired_row_identity": identity,
                "scores": values,
                "statuses": statuses,
                "complete": all(value is not None for value in values.values()),
            }
        )
    return tuple(table)
