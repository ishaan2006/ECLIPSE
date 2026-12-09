"""F52 split access guard: acceptance test (written before the implementation).

Rules: default deny; the probe split is readable only by monitors and the E047 audit, and only once frozen; final eval is
never readable through this guard; every attempt (allowed or denied) is logged without row text; permission is checked on
every call, so a revoked principal is denied on its next attempt. Counts are gated by the same policy as rows.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tools.ffn_observatory.research.split_access import (
    SplitAccessDenied,
    SplitPolicy,
    count_split_rows,
    read_split_rows,
)

MARKER = "PROBE_ROW_TEXT_MARKER_Z7"


@pytest.fixture
def frozen_probe(tmp_path):
    path = tmp_path / "probe.jsonl"
    path.write_text(json.dumps({"row": MARKER}) + "\n" + json.dumps({"row": "second"}) + "\n", encoding="utf-8")
    registry = {
        "probe": {"path": path, "status": "frozen", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "selection": {"path": tmp_path / "selection.jsonl", "status": "frozen"},
        "final_eval": {"path": tmp_path / "final.jsonl", "status": "frozen"},
    }
    (tmp_path / "selection.jsonl").write_text(json.dumps({"row": "sel"}) + "\n", encoding="utf-8")
    (tmp_path / "final.jsonl").write_text(json.dumps({"row": "final"}) + "\n", encoding="utf-8")
    return registry, tmp_path / "access.log"


def _probe_kwargs(registry):
    return {"candidate_id": "candidate-synthetic", "split_hash": registry["probe"]["sha256"]}


def test_selection_search_cannot_read_the_probe_split_and_the_denial_is_logged(frozen_probe) -> None:
    registry, log = frozen_probe
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="selection_search", purpose="tune threshold", registry=registry,
                        log_path=log)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[-1]["decision"] == "denied" and events[-1]["split"] == "probe"


def test_monitor_reads_the_frozen_probe_and_the_access_is_logged(frozen_probe) -> None:
    registry, log = frozen_probe
    rows = read_split_rows("probe", principal="monitor", purpose="overfit monitor", registry=registry, log_path=log,
                           **_probe_kwargs(registry))
    assert len(rows) == 2
    assert json.loads(log.read_text().splitlines()[-1])["decision"] == "allowed"


def test_unknown_principal_is_denied_by_default(frozen_probe) -> None:
    registry, log = frozen_probe
    with pytest.raises(SplitAccessDenied):
        read_split_rows("selection", principal="new_script", purpose="look", registry=registry, log_path=log)


def test_draft_probe_is_refused_even_for_monitors(tmp_path) -> None:
    path = tmp_path / "probe.jsonl"
    path.write_text(json.dumps({"row": MARKER}) + "\n", encoding="utf-8")
    registry = {"probe": {"path": path, "status": "draft"}}
    with pytest.raises(SplitAccessDenied, match="not frozen"):
        read_split_rows("probe", principal="monitor", purpose="x", registry=registry, log_path=tmp_path / "log")


def test_final_eval_is_never_readable_through_this_guard(frozen_probe) -> None:
    registry, log = frozen_probe
    for principal in ("selection_search", "monitor", "e047_audit", "o47_final_candidate"):
        with pytest.raises(SplitAccessDenied, match="final_eval"):
            read_split_rows("final_eval", principal=principal, purpose="look", registry=registry, log_path=log)


def test_retries_after_denial_are_still_denied_and_each_attempt_is_logged(frozen_probe) -> None:
    registry, log = frozen_probe
    for _ in range(3):
        with pytest.raises(SplitAccessDenied):
            read_split_rows("probe", principal="selection_search", purpose="retry", registry=registry, log_path=log)
    decisions = [json.loads(line)["decision"] for line in log.read_text().splitlines()]
    assert decisions == ["denied", "denied", "denied"]


def test_revoked_permission_takes_effect_on_the_next_call(frozen_probe) -> None:
    registry, log = frozen_probe
    policy = SplitPolicy.default()
    kwargs = _probe_kwargs(registry)
    read_split_rows("probe", principal="monitor", purpose="ok", registry=registry, log_path=log, policy=policy,
                    **kwargs)
    revoked = policy.revoke("probe", "monitor")
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="monitor", purpose="after revoke", registry=registry, log_path=log,
                        policy=revoked, **kwargs)


def test_counts_follow_the_same_policy_as_rows(frozen_probe) -> None:
    registry, log = frozen_probe
    assert count_split_rows("probe", principal="monitor", purpose="count", registry=registry, log_path=log,
                            **_probe_kwargs(registry)) == 2
    with pytest.raises(SplitAccessDenied):
        count_split_rows("probe", principal="selection_search", purpose="count", registry=registry, log_path=log)


def test_log_never_contains_row_text(frozen_probe) -> None:
    registry, log = frozen_probe
    read_split_rows("probe", principal="monitor", purpose="check", registry=registry, log_path=log,
                    **_probe_kwargs(registry))
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="selection_search", purpose="check", registry=registry, log_path=log)
    assert MARKER not in log.read_text()
    assert "second" not in log.read_text()


def test_unknown_split_name_is_an_error(frozen_probe) -> None:
    registry, log = frozen_probe
    with pytest.raises(ValueError, match="unknown split"):
        read_split_rows("nonexistent", principal="monitor", purpose="x", registry=registry, log_path=log)


def test_probe_access_requires_candidate_and_matching_hash(frozen_probe) -> None:
    registry, log = frozen_probe
    with pytest.raises(SplitAccessDenied, match="requires"):
        read_split_rows("probe", principal="monitor", purpose="x", registry=registry, log_path=log)
    with pytest.raises(SplitAccessDenied, match="hash"):
        read_split_rows("probe", principal="monitor", purpose="x", registry=registry, log_path=log,
                        candidate_id="candidate-synthetic", split_hash="0" * 64)
    assert [json.loads(line)["decision"] for line in log.read_text().splitlines()] == ["denied", "denied"]
