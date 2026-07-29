# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run-level STREAMING_ONLY gate relaxation for graph-IR workloads."""

from __future__ import annotations

from pathlib import Path

import pytest
from pytest import param

from aiperf.common.enums import MetricFlags
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.metrics.accumulator import MetricsAccumulator
from aiperf.metrics.types.request_latency_metric import RequestLatencyMetric
from aiperf.metrics.types.ttft_metric import TTFTMetric
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor
from tests.unit.conftest import make_run_from_cli
from tests.unit.post_processors.conftest import create_metric_records_data

DYNAMO_NESTED = (
    Path(__file__).parents[1]
    / "dataset"
    / "graph"
    / "adapters"
    / "fixtures"
    / "dynamo_nested"
    / "nested_2_level.jsonl.gz"
)


def _graph_run() -> BenchmarkRun:
    """Real resolved graph-workload BenchmarkRun over a dynamo trace fixture."""
    cfg = CLIConfig(
        model_names=["test-model"],
        input_file=str(DYNAMO_NESTED),
        tokenizer_name="builtin",
    )
    return make_run_from_cli(cfg)


def _streaming_only_disallowed(run: BenchmarkRun) -> bool:
    """Whether the run-level gate suppresses STREAMING_ONLY metrics."""
    _, disallowed = BaseMetricsProcessor(run).get_filters()
    return bool(disallowed & MetricFlags.STREAMING_ONLY)


class TestStreamingOnlyGate:
    """Gate matrix for MetricFlags.STREAMING_ONLY over (global flag, workload)."""

    @pytest.mark.parametrize(
        ("streaming", "expect_disallowed"),
        [
            param(True, False, id="global_on_allows"),
            # With the global flag off nothing in a synthetic run can stream, so
            # the gate still fires. Unchanged behavior.
            param(False, True, id="global_off_disallows"),
        ],
    )  # fmt: skip
    def test_non_graph_gate_follows_global_flag(
        self, mock_run, streaming: bool, expect_disallowed: bool
    ) -> None:
        """For a synthetic dataset the gate tracks the global streaming flag."""
        mock_run.cfg.endpoint.streaming = streaming
        assert _streaming_only_disallowed(mock_run) is expect_disallowed

    @pytest.mark.parametrize(
        "streaming",
        [
            param(True, id="global_on"),
            param(False, id="global_off"),
        ],
    )  # fmt: skip
    def test_graph_workload_always_allows_streaming(self, streaming: bool) -> None:
        """Graph-IR workloads stream per-request, so the gate never fires regardless of the global flag."""
        run = _graph_run()
        run.cfg.endpoint.streaming = streaming
        assert _streaming_only_disallowed(run) is False

    def test_predicate_true_for_graph_false_for_synthetic(self, mock_run) -> None:
        """The graph-workload predicate distinguishes a real graph run from a synthetic one."""
        # Guards against MagicMock-path drift: the predicate reads real resolved
        # config, so it must not merely auto-create a truthy attribute path.
        assert BaseMetricsProcessor(mock_run)._is_graph_workload() is False
        assert BaseMetricsProcessor(_graph_run())._is_graph_workload() is True


class TestEmptyStreamedSubset:
    """A graph run whose records are all non-streamed leaves TTFT absent."""

    @pytest.mark.asyncio
    async def test_all_non_streamed_records_leave_ttft_absent(self) -> None:
        """With the gate relaxed but no record carrying the TTFT tag, the accumulator omits TTFT silently."""
        # TTFT is applicable (gate relaxed) yet the per-record streamed
        # predicate never fires, so summarize() must neither raise nor warn.
        accumulator = MetricsAccumulator(_graph_run())

        for i in range(3):
            msg = create_metric_records_data(
                x_request_id=f"r-{i}",
                request_start_ns=1_000_000_000 + i,
                results=[{RequestLatencyMetric.tag: 42.0}],
            )
            await accumulator.process_record(msg)

        summary = await accumulator.summarize()
        assert RequestLatencyMetric.tag in summary.results
        assert TTFTMetric.tag not in summary.results
