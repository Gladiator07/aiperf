# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hidden streamed-request predicate and the visible streamed-request-count aggregate."""

import pytest
from pytest import approx, param

from aiperf.common.constants import STREAMED_REQUEST_COUNT_TAG, STREAMED_REQUEST_TAG
from aiperf.common.enums import MetricConsoleGroup, MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ErrorDetails, ParsedResponseRecord
from aiperf.metrics.accumulator import MetricsAccumulator
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.metric_registry import MetricRegistry
from aiperf.metrics.types.inter_chunk_latency_metric import InterChunkLatencyMetric
from aiperf.metrics.types.inter_token_latency_metric import InterTokenLatencyMetric
from aiperf.metrics.types.stream_latency_metrics import StreamSetupLatencyMetric
from aiperf.metrics.types.streamed_request_count_metric import (
    StreamedRequestCountMetric,
)
from aiperf.metrics.types.streamed_request_metric import StreamedRequestMetric
from aiperf.metrics.types.time_to_first_output_token_metric import (
    TimeToFirstOutputTokenMetric,
)
from aiperf.metrics.types.ttft_metric import TTFTMetric
from aiperf.metrics.types.ttst_metric import TTSTMetric
from tests.unit.conftest import make_benchmark_run
from tests.unit.metrics.conftest import create_record, run_simple_metrics_pipeline
from tests.unit.post_processors.conftest import create_metric_records_data

# Streaming metrics whose _parse_record reads response timing directly, so they
# carry the explicit membership guard + a required_metrics dependency on the
# per-record streaming predicate.
GUARDED_STREAMING_METRICS = [
    TTFTMetric,
    TTSTMetric,
    InterChunkLatencyMetric,
    TimeToFirstOutputTokenMetric,
    StreamSetupLatencyMetric,
]

# The predicate and its visible aggregate answer the same per-record question
# ("did this record stream on the wire?"), so their parse paths must match.
STREAM_GATED_METRICS = [StreamedRequestMetric, StreamedRequestCountMetric]


def _mixed_records() -> list[ParsedResponseRecord]:
    """Three records where the first and last streamed and the middle one did not."""
    return [
        create_record(start_ns=100, responses=[110], streamed=True),
        create_record(start_ns=200, responses=[210], streamed=False),
        create_record(start_ns=300, responses=[310], streamed=True),
    ]


class TestStreamGatedParseRecord:
    """Per-record parse behavior shared by the predicate and its visible aggregate."""

    @pytest.mark.parametrize(
        "metric_cls",
        [param(m, id=m.tag) for m in STREAM_GATED_METRICS],
    )  # fmt: skip
    def test_parse_record_returns_one_for_streamed(self, metric_cls: type) -> None:
        """A streamed record parses to 1."""
        record = create_record(start_ns=100, responses=[110], streamed=True)
        assert metric_cls().parse_record(record, MetricRecordDict()) == 1

    @pytest.mark.parametrize(
        "metric_cls",
        [param(m, id=m.tag) for m in STREAM_GATED_METRICS],
    )  # fmt: skip
    def test_parse_record_raises_for_non_streamed(self, metric_cls: type) -> None:
        """A non-streamed record raises NoMetricValue rather than parsing to 0."""
        record = create_record(start_ns=100, responses=[110], streamed=False)
        with pytest.raises(NoMetricValue):
            metric_cls().parse_record(record, MetricRecordDict())

    @pytest.mark.parametrize(
        ("metric_cls", "console_group"),
        [
            param(StreamedRequestMetric, MetricConsoleGroup.NONE, id="predicate_hidden"),
            param(
                StreamedRequestCountMetric,
                MetricConsoleGroup.DEFAULT,
                id="aggregate_visible",
            ),
        ],
    )  # fmt: skip
    def test_console_group(
        self, metric_cls: type, console_group: MetricConsoleGroup
    ) -> None:
        """The constant-1 predicate gate is console-hidden; its aggregate is displayed."""
        assert metric_cls.console_group == console_group


class TestStreamedRequestPredicate:
    """The hidden per-record predicate that gates streaming metrics."""

    def test_predicate_only_present_for_streamed_records(self) -> None:
        """Only streamed records carry a per-record predicate value."""
        results = run_simple_metrics_pipeline(_mixed_records(), STREAMED_REQUEST_TAG)
        assert results[STREAMED_REQUEST_TAG] == [1, 1]

    def test_predicate_allows_invalid_streamed_record(self) -> None:
        """The predicate deliberately represents streaming-mode error records too."""
        error = create_record(start_ns=100, responses=[], streamed=True)
        error.request.error = ErrorDetails(type="TestError", message="request failed")

        assert error.valid is False
        assert StreamedRequestMetric().parse_record(error, MetricRecordDict()) == 1

    @pytest.mark.asyncio
    async def test_predicate_absent_from_summary_export(self) -> None:
        """The predicate is INTERNAL, so summarize() drops it while keeping the aggregate."""
        # The accumulator keeps the hidden predicate available for dependent
        # metrics, then filters the meaningless constant-1 stat row out of the
        # final summary while retaining the visible streamed_request_count.
        assert StreamedRequestMetric.has_flags(MetricFlags.INTERNAL)

        accumulator = MetricsAccumulator(make_benchmark_run())
        accumulator._derive_funcs = {}
        await accumulator.process_record(
            create_metric_records_data(
                x_request_id="stream-1",
                results=[
                    {
                        StreamedRequestMetric.tag: 1,
                        StreamedRequestCountMetric.tag: 2,
                    }
                ],
            )
        )

        summary_tags = set((await accumulator.summarize()).results)
        assert StreamedRequestMetric.tag not in summary_tags
        assert StreamedRequestCountMetric.tag in summary_tags


class TestStreamedRequestCountMetric:
    """The visible aggregate denominator displayed beside Request Count."""

    def test_count_no_records(self) -> None:
        """No records means no aggregate value (not a 0 default)."""
        results = run_simple_metrics_pipeline([], STREAMED_REQUEST_COUNT_TAG)
        assert STREAMED_REQUEST_COUNT_TAG not in results

    def test_count_aggregates_streamed_and_skips_non_streamed(self) -> None:
        """The aggregate counts only records that streamed on the wire."""
        results = run_simple_metrics_pipeline(
            _mixed_records(), STREAMED_REQUEST_COUNT_TAG
        )
        assert results[STREAMED_REQUEST_COUNT_TAG] == approx(2)

    @pytest.mark.parametrize(
        "num_streamed",
        [
            param(1, id="one"),
            param(3, id="three"),
            param(10, id="ten"),
            param(100, id="hundred"),
        ],
    )  # fmt: skip
    def test_count_matches_streamed_record_count(self, num_streamed: int) -> None:
        """The aggregate equals the number of streamed records."""
        records = [
            create_record(start_ns=100 * i, streamed=True) for i in range(num_streamed)
        ]
        results = run_simple_metrics_pipeline(records, STREAMED_REQUEST_COUNT_TAG)
        assert results[STREAMED_REQUEST_COUNT_TAG] == approx(num_streamed)


class TestStreamingMetricGating:
    """Streaming metrics must skip non-streamed records instead of mis-reporting them."""

    def test_ttft_skips_non_streamed_record(self) -> None:
        """A non-streamed record must NOT produce a TTFT value (the pollution bug)."""
        # Pre-fix, TTFT computed `first content response - start` even when the
        # sole TextResponse timestamp was the completion time, so the full
        # request latency was reported as TTFT.
        record = create_record(start_ns=100, responses=[150], streamed=False)

        # Full pipeline: TTFT is absent because the predicate never fires.
        results = run_simple_metrics_pipeline([record], TTFTMetric.tag)
        assert TTFTMetric.tag not in results

        # Inline guard: _parse_record raises when the predicate tag is absent.
        with pytest.raises(NoMetricValue):
            TTFTMetric()._parse_record(record, MetricRecordDict())

    def test_ttft_computes_for_streamed_record(self) -> None:
        """A streamed record yields the unchanged TTFT value."""
        record = create_record(start_ns=100, responses=[110, 120], streamed=True)

        # Full pipeline computes the predicate first, then TTFT (110 - 100 = 10).
        results = run_simple_metrics_pipeline([record], TTFTMetric.tag)
        assert results[TTFTMetric.tag] == [10]

        # Direct parse with the predicate primed (dependency order).
        primed = MetricRecordDict()
        primed[STREAMED_REQUEST_TAG] = 1
        assert TTFTMetric().parse_record(record, primed) == 10

    def test_inter_token_latency_inherits_skip_for_non_streamed(self) -> None:
        """ITL consumes only guarded metrics, so it inherits the skip transitively."""
        record = create_record(start_ns=100, responses=[110, 120, 130], streamed=False)
        results = run_simple_metrics_pipeline([record], InterTokenLatencyMetric.tag)
        assert InterTokenLatencyMetric.tag not in results

    @pytest.mark.parametrize(
        "metric_cls",
        [param(m, id=m.tag) for m in GUARDED_STREAMING_METRICS],
    )  # fmt: skip
    def test_guarded_metrics_declare_dependency(self, metric_cls: type) -> None:
        """Every directly-guarded metric declares the predicate in required_metrics."""
        assert metric_cls.required_metrics is not None
        assert STREAMED_REQUEST_TAG in metric_cls.required_metrics

    @pytest.mark.parametrize(
        "metric_cls",
        [param(m, id=m.tag) for m in GUARDED_STREAMING_METRICS],
    )  # fmt: skip
    def test_guarded_metric_parse_raises_without_predicate(
        self, metric_cls: type
    ) -> None:
        """Each guarded metric raises NoMetricValue when the predicate is absent."""
        # An absent predicate tag in record_metrics is exactly how a
        # non-streamed record reaches these metrics.
        record = create_record(start_ns=100, responses=[110, 120], streamed=False)
        with pytest.raises(NoMetricValue):
            metric_cls()._parse_record(record, MetricRecordDict())

    def test_dependency_order_places_predicate_before_dependents(self) -> None:
        """Topological sort computes the predicate before its dependents."""
        order = MetricRegistry.create_dependency_order_for([TTFTMetric.tag])
        assert STREAMED_REQUEST_TAG in order
        assert order.index(STREAMED_REQUEST_TAG) < order.index(TTFTMetric.tag)
