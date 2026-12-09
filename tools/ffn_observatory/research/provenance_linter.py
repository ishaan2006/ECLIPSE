"""R99 structured provenance and experiment-spec linter [host].

Input is a JSON-like object, not Markdown. Factual claims require exactly one of [paper], [mine], [v2].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.ffn_observatory.research.kill_criteria import validate_criterion

PROVENANCE_TAGS = frozenset({"paper", "mine", "v2"})
REQUIRED_FIELDS = ("prediction", "kill_criterion", "claims")


def lint_experiment_spec(spec: object, *, evidence_root: Path | None = None) -> dict:
    """Lint required fields, numeric kill criterion, claim tags, references, and evidence paths.

    Claim form: ``{"text": ..., "tag": "paper|mine|v2", "references": [...],
    "evidence": [...], "status": "proposed"}``. Paper/v2 claims require references;
    mine claims require evidence or explicit ``status: proposed``. Evidence entries are
    repository-relative paths and are checked against ``evidence_root`` when supplied.
    """
    issues: list[dict] = []
    if not isinstance(spec, Mapping):
        return {"valid": False, "block_real_spec": True, "issues": [_issue("invalid_spec", "spec must be an object")]}
    for field in REQUIRED_FIELDS:
        if field not in spec or spec[field] is None or spec[field] == "":
            issues.append(_issue("missing_required_field", f"required field {field!r} is missing", field=field))
    if "prediction" in spec and not isinstance(spec["prediction"], (str, Mapping)):
        issues.append(_issue("invalid_prediction", "prediction must be structured data or non-empty text", field="prediction"))
    elif isinstance(spec.get("prediction"), str) and not spec["prediction"].strip():
        issues.append(_issue("missing_required_field", "prediction must not be blank", field="prediction"))
    if "kill_criterion" in spec:
        try:
            validate_criterion(spec["kill_criterion"])
        except (TypeError, ValueError) as error:
            issues.append(_issue("invalid_kill_criterion", str(error), field="kill_criterion"))

    claims = spec.get("claims", [])
    if not isinstance(claims, Sequence) or isinstance(claims, (str, bytes)):
        issues.append(_issue("invalid_claims", "claims must be a list", field="claims"))
        claims = []
    for index, claim in enumerate(claims):
        location = f"claims[{index}]"
        if not isinstance(claim, Mapping):
            issues.append(_issue("invalid_claim", f"{location} must be an object", location=location))
            continue
        if not isinstance(claim.get("text"), str) or not claim["text"].strip():
            issues.append(_issue("missing_claim_text", f"{location} needs non-empty text", location=location))
        tag = claim.get("tag")
        if tag not in PROVENANCE_TAGS:
            issues.append(_issue("missing_or_invalid_provenance_tag", f"{location} tag must be one of {sorted(PROVENANCE_TAGS)}", location=location))
            continue
        references = claim.get("references", [])
        evidence = claim.get("evidence", [])
        if not isinstance(references, list) or not all(isinstance(item, str) and item.strip() for item in references):
            issues.append(_issue("invalid_references", f"{location} references must be a list of non-empty strings", location=location))
            references = []
        if not isinstance(evidence, list) or not all(isinstance(item, str) and item.strip() for item in evidence):
            issues.append(_issue("invalid_evidence", f"{location} evidence must be a list of non-empty repository-relative paths", location=location))
            evidence = []
        if tag in {"paper", "v2"} and not references:
            issues.append(_issue("missing_reference", f"{location} tagged [{tag}] requires a source reference", location=location))
        if tag == "mine" and not evidence and claim.get("status") != "proposed":
            issues.append(_issue("missing_mine_evidence_or_proposed_status", f"{location} tagged [mine] requires evidence or status='proposed'", location=location))
        if evidence_root is not None:
            for evidence_path in evidence:
                relative = Path(evidence_path)
                if relative.is_absolute() or ".." in relative.parts:
                    issues.append(_issue("invalid_evidence_path", f"{location} evidence path must stay relative to evidence_root", location=location, path=evidence_path))
                    continue
                if not (evidence_root / relative).is_file():
                    issues.append(_issue("dangling_evidence", f"{location} evidence file does not exist", location=location, path=evidence_path))
    return {
        "valid": not issues,
        "block_real_spec": bool(issues),
        "issues": issues,
        "claim_count": len(claims),
    }


def _issue(code: str, message: str, **details: object) -> dict:
    return {"code": code, "message": message, **details}
