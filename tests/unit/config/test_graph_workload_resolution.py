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


def test_explicit_non_graph_format_vetoes_graph_timing() -> None:
    """An explicit graph-incompatible ``--custom-dataset-type`` vetoes graph timing even when the input file sniffs as a graph workload."""
    from aiperf.common.enums import DatasetFormat
    from aiperf.plugin.enums import TimingMode
    from aiperf.timing.config import TimingConfig

    run = _run(
        input_file=str(GRAPH_MIN),
        custom_dataset_type=DatasetFormat.MULTI_TURN,
        warmup_request_count=2,
        request_count=3,
    )
    tc = TimingConfig.from_run(run)
    assert tc.phase_configs
    assert all(p.timing_mode != TimingMode.GRAPH_IR for p in tc.phase_configs), (
        "an explicit graph-incompatible --custom-dataset-type must veto graph "
        "timing even though the input file sniffs as a graph workload"
    )
