# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph-ness is derived at most once per run, either eagerly by the resolver chain or lazily via the memoizing accessor."""

from __future__ import annotations

from pathlib import Path

import pytest

from aiperf.config.dataset.resolver import DatasetResolver
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.resolution.plan import BenchmarkRun
from tests.unit.config.conftest import GRAPH_TRACE_FIXTURE as GRAPH_MIN
from tests.unit.conftest import make_run_from_cli


def _run(**cli_overrides: object) -> BenchmarkRun:
    """Build an un-chained ``BenchmarkRun`` from CLI flags (no resolver chain applied)."""
    cfg = CLIConfig(model_names=["test-model"], **cli_overrides)
    return make_run_from_cli(cfg)


def test_graph_file_resolves_ref_at_resolver_chain_time() -> None:
    """A graph trace input file resolves a ``GraphWorkloadRef`` during the resolver chain."""
    run = _run(input_file=str(GRAPH_MIN))
    DatasetResolver().resolve(run)
    assert run.resolved.graph_workload_resolved is True
    ref = run.resolved.graph_workload
    assert ref is not None
    assert ref.format == "dynamo_trace"
    assert ref.path == GRAPH_MIN


def test_synthetic_run_resolves_none_with_marker() -> None:
    """A synthetic run resolves to None but still sets the marker, distinguishing "not a graph run" from "never checked"."""
    run = _run()
    DatasetResolver().resolve(run)
    assert run.resolved.graph_workload_resolved is True
    assert run.resolved.graph_workload is None


def test_accessor_derives_once_and_memoizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a chain-less run the accessor derives exactly once and returns the same ref thereafter."""
    from aiperf.dataset.graph import workload_detect

    run = _run(input_file=str(GRAPH_MIN))
    calls: list[Path] = []
    real_detect = workload_detect._detect_graph_workload_format

    def spy(path: Path):
        calls.append(path)
        return real_detect(path)

    monkeypatch.setattr(workload_detect, "_detect_graph_workload_format", spy)
    first = workload_detect.resolve_graph_workload(run)
    second = workload_detect.resolve_graph_workload(run)
    assert first is not None
    assert first.format == "dynamo_trace"
    assert second is first
    assert len(calls) == 1, "the second accessor call must read the memo"


def test_graph_format_override_wins_without_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit ``--graph-format`` decides the format without invoking registry detection at all."""
    from aiperf.dataset.graph import workload_detect

    plain = tmp_path / "plain.jsonl"
    plain.write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')
    run = _run(input_file=str(plain), graph_format="dynamo_trace")
    calls: list[Path] = []
    monkeypatch.setattr(
        workload_detect, "_detect_graph_workload_format", lambda p: calls.append(p)
    )
    ref = workload_detect.resolve_graph_workload(run)
    assert ref is not None
    assert ref.format == "dynamo_trace"
    assert ref.path == plain
    assert calls == [], "--graph-format must short-circuit registry detection"


def test_graph_format_bypasses_custom_dataset_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit graph adapter bypasses custom dataset type detection."""
    run = _run(
        input_file=str(GRAPH_MIN),
        graph_format="dynamo_trace",
        request_count=3,
    )
    monkeypatch.setattr(
        DatasetResolver,
        "_detect_type",
        lambda _path: pytest.fail("graph_format must skip custom detection"),
    )

    DatasetResolver().resolve(run)

    assert run.resolved.graph_workload is not None
    assert run.resolved.graph_workload.format == "dynamo_trace"


def test_explicit_graph_format_makes_resolution_failure_loud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With ``--graph-format`` given, a resolution failure raises instead of degrading.

    Without the override the same failure returns ``None`` (best-effort sniff).
    With it the user has ASSERTED this is a graph workload, so falling back to
    the linear pipeline would be a silently wrong run.
    """
    from aiperf.dataset.graph import workload_detect

    plain = tmp_path / "plain.jsonl"
    plain.write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')

    def _boom(*a: object, **k: object):
        raise RuntimeError("ref build exploded")

    # Fail AFTER the override is read, so the two runs below differ only in
    # whether --graph-format was given.
    monkeypatch.setattr(
        "aiperf.config.resolution.plan.GraphWorkloadRef", _boom, raising=True
    )

    with pytest.raises(RuntimeError, match="ref build exploded"):
        workload_detect.resolve_graph_workload(
            _run(input_file=str(plain), graph_format="dynamo_trace")
        )
    # Same failure, no assertion from the user: best-effort, degrade to None.
    assert (
        workload_detect.resolve_graph_workload(_run(input_file=str(GRAPH_MIN))) is None
    )


def test_explicit_custom_dataset_type_bypasses_graph_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit custom loader prevents graph adapter sniffing."""
    from aiperf.common.enums import DatasetFormat
    from aiperf.dataset.graph import workload_detect

    run = _run(
        input_file=str(GRAPH_MIN),
        custom_dataset_type=DatasetFormat.MULTI_TURN,
        request_count=3,
    )
    monkeypatch.setattr(
        workload_detect,
        "_detect_graph_workload_format",
        lambda _path: pytest.fail("explicit custom type must skip graph detection"),
    )
    monkeypatch.setattr(
        DatasetResolver,
        "_count_records_and_sessions",
        lambda _self, _path, _type: (1, 1),
    )

    DatasetResolver().resolve(run)

    assert run.resolved.graph_workload_resolved is True
    assert run.resolved.graph_workload is None


def test_explicit_single_turn_bypasses_graph_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicitly selected default custom loader also bypasses detection."""
    from aiperf.common.enums import DatasetFormat
    from aiperf.dataset.graph import workload_detect

    run = _run(
        input_file=str(GRAPH_MIN),
        custom_dataset_type=DatasetFormat.SINGLE_TURN,
        request_count=3,
    )
    monkeypatch.setattr(
        workload_detect,
        "_detect_graph_workload_format",
        lambda _path: pytest.fail("explicit single_turn must skip graph detection"),
    )
    monkeypatch.setattr(
        DatasetResolver,
        "_count_records_and_sessions",
        lambda _self, _path, _type: (1, 1),
    )

    DatasetResolver().resolve(run)

    assert run.resolved.graph_workload is None


def test_graph_format_and_custom_dataset_type_raises() -> None:
    """The two explicit dataset selectors conflict before workload detection."""
    from aiperf.common.enums import DatasetFormat
    from tests.unit.conftest import make_run_from_cli

    with pytest.raises(ValueError, match="mutually exclusive"):
        make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                input_file=str(GRAPH_MIN),
                graph_format="dynamo_trace",
                custom_dataset_type=DatasetFormat.MULTI_TURN,
                request_count=3,
            )
        )
