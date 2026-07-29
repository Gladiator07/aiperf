# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request stream override for graph credits (Task 2)."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.common.enums import CreditPhase, ModelSelectionStrategy
from aiperf.common.models import EndpointInfo
from aiperf.common.models.model_endpoint_info import (
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.common.models.record_models import RequestInfo
from aiperf.graph.worker_materialize import apply_run_level_payload_options
from aiperf.plugin.enums import EndpointType


def _endpoint(
    *,
    streaming: bool,
    use_server_token_count: bool = False,
    extra: list[tuple[str, object]] | None = None,
) -> EndpointInfo:
    """A chat endpoint carrying the run-level streaming/token-count flags."""
    return EndpointInfo(
        type=EndpointType.CHAT,
        streaming=streaming,
        use_server_token_count=use_server_token_count,
        extra=extra or [],
    )


@pytest.mark.parametrize(
    "override,glob,expected",
    [
        param(True, False, True, id="node-stream-wins-over-global-off"),
        param(False, True, False, id="node-nonstream-wins-over-global-on"),
        param(None, True, True, id="no-override-follows-global-on"),
        param(None, False, False, id="no-override-follows-global-off"),
    ],
)  # fmt: skip
def test_apply_run_level_stream_precedence(
    override: bool | None, glob: bool, expected: bool
) -> None:
    """Recorded per-node mode wins; ``None`` follows the global flag."""
    payload = {"stream": "stale"}
    apply_run_level_payload_options(
        payload, _endpoint(streaming=glob), stream_override=override
    )
    assert payload["stream"] is expected


@pytest.mark.parametrize(
    ("override", "glob", "expected_stream", "expected_options"),
    [
        param(False, True, False, None, id="override-off-beats-global-on-no-usage"),
        param(
            True,
            False,
            True,
            {"include_usage": True},
            id="override-on-beats-global-off-usage-forced",
        ),
    ],
)  # fmt: skip
def test_include_usage_follows_final_stream(
    override: bool,
    glob: bool,
    expected_stream: bool,
    expected_options: dict[str, bool] | None,
) -> None:
    """``include_usage`` keys on the FINAL stamped ``stream``, not the global flag."""
    payload: dict[str, object] = {
        "messages": [{"role": "user", "content": "hi"}],
        "stream": not expected_stream,
    }

    apply_run_level_payload_options(
        payload,
        _endpoint(streaming=glob, use_server_token_count=True),
        stream_override=override,
    )

    assert payload["stream"] is expected_stream
    if expected_options is None:
        assert "stream_options" not in payload
    else:
        assert payload["stream_options"] == expected_options


def test_request_info_stream_override_defaults_none() -> None:
    """A plain (non-graph) ``RequestInfo`` construction leaves the override None."""
    model_endpoint = ModelEndpointInfo(
        models=ModelListInfo(
            models=[ModelInfo(name="test-model")],
            model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
        ),
        endpoint=EndpointInfo(
            type=EndpointType.CHAT, base_url="http://localhost:8000/v1/chat"
        ),
    )
    request_info = RequestInfo(
        model_endpoint=model_endpoint,
        turns=[],
        turn_index=0,
        credit_num=0,
        credit_phase=CreditPhase.PROFILING,
        x_request_id="rid",
        x_correlation_id="cid",
        conversation_id="conv",
    )
    assert request_info.stream_override is None
