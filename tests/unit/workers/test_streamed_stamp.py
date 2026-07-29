# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``RequestRecord.streamed`` is stamped from the effective per-request wire mode."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import param

from aiperf.common.models.model_endpoint_info import ModelEndpointInfo
from aiperf.common.models.record_models import ErrorDetails, RequestRecord
from aiperf.plugin.enums import TransportType
from aiperf.workers.inference_client import InferenceClient
from tests.unit.workers.conftest import make_model_endpoint


@pytest.fixture
def mock_http_transport_entry() -> MagicMock:
    """Transport registry entry advertising the http/https url schemes."""
    entry = MagicMock()
    entry.name = TransportType.HTTP.value
    entry.metadata = {"url_schemes": ["http", "https"]}
    return entry


@pytest.fixture
def model_endpoint() -> ModelEndpointInfo:
    """Single-model chat endpoint the client under test is built around."""
    return make_model_endpoint("http://localhost:8000/v1/test")


@pytest.fixture
def inference_client(
    model_endpoint: ModelEndpointInfo, mock_http_transport_entry: MagicMock
) -> InferenceClient:
    """InferenceClient with its endpoint and transport plugins mocked out."""
    mock_transport = MagicMock()
    mock_endpoint = MagicMock()
    mock_endpoint.get_endpoint_headers.return_value = {}
    mock_endpoint.get_endpoint_params.return_value = {}
    mock_endpoint.format_payload.return_value = {}

    def mock_get_class(protocol: str, name: str):
        if protocol == "endpoint":
            return lambda **kwargs: mock_endpoint
        if protocol == "transport":
            return lambda **kwargs: mock_transport
        raise ValueError(f"Unknown protocol: {protocol}")

    with (
        patch(
            "aiperf.workers.inference_client.plugins.get_class",
            side_effect=mock_get_class,
        ),
        patch(
            "aiperf.workers.inference_client.plugins.list_entries",
            return_value=[mock_http_transport_entry],
        ),
    ):
        return InferenceClient(
            model_endpoint=model_endpoint, service_id="test-service-id"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_override,global_streaming,expected",
    [
        param(True, False, True, id="override_true_stamps_true"),
        param(False, True, False, id="override_false_beats_global_true"),
    ],
)  # fmt: skip
async def test_per_request_override_decides_streamed_stamp(
    inference_client: InferenceClient,
    sample_request_info,
    stream_override: bool,
    global_streaming: bool,
    expected: bool,
) -> None:
    """The per-request streaming override, not the global endpoint setting, sets ``streamed``."""
    request_info = sample_request_info
    request_info.model_endpoint.endpoint.streaming = global_streaming
    request_info.stream_override = stream_override
    inference_client.transport.send_request = AsyncMock(
        return_value=RequestRecord(request_info=request_info)
    )

    record = await inference_client.send_request(request_info)

    assert record.streamed is expected


@pytest.mark.asyncio
async def test_error_record_still_stamped_with_effective_mode(
    inference_client: InferenceClient, sample_request_info
) -> None:
    """An error record reflects the mode the request was SENT with."""
    # A mid-stream error is still a streamed send, so the ground-truth stamp
    # tracks the effective wire mode rather than whether a response arrived.
    request_info = sample_request_info
    request_info.stream_override = True
    error_record = RequestRecord(
        request_info=request_info,
        error=ErrorDetails(type="TestError", message="boom"),
    )
    inference_client.transport.send_request = AsyncMock(return_value=error_record)

    record = await inference_client.send_request(request_info)

    assert record.has_error
    assert record.streamed is True
