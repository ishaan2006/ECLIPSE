"""F110: ordered verification gates with O47-protected final-eval authorization."""

from __future__ import annotations

from collections.abc import Mapping

VERIFICATION_STAGES = (
    "unit_tests_and_golden_vectors",
    "selection_rows",
    "probe_split",
    "150_row_eval",
    "cemu",
)


def verification_hierarchy(
    results: Mapping[str, bool], *, o47_authorized: bool = False
) -> list[dict[str, object]]:
    """Report gates in plan order. A failed cheaper gate vetoes every later stage."""
    report: list[dict[str, object]] = []
    vetoed = False
    for stage in VERIFICATION_STAGES:
        if vetoed:
            report.append({"stage": stage, "status": "vetoed", "reason": "earlier cheaper check failed"})
            continue
        if stage == "150_row_eval" and not o47_authorized:
            report.append({"stage": stage, "status": "locked", "reason": "O47 ledger does not authorize this final candidate"})
            vetoed = True
            continue
        if stage not in results:
            report.append({"stage": stage, "status": "not_run", "reason": "result not supplied"})
            continue
        passed = results[stage]
        if not isinstance(passed, bool):
            raise TypeError(f"verification result for {stage} must be boolean")
        report.append({"stage": stage, "status": "passed" if passed else "failed"})
        if not passed:
            vetoed = True
    return report
