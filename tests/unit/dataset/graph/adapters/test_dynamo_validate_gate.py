# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every ``from_dynamo_trace`` shape must emit zero ERROR-severity issues from the full graph validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pytest import param

from aiperf.dataset.graph.adapters.dynamo.trace import from_dynamo_trace
from aiperf.dataset.graph.models import ParsedGraph
from aiperf.dataset.graph.validator import (
    ValidationIssue,
    ValidationSeverity,
    validate,
)

from .conftest import write_jsonl

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "dynamo_nested"


def _blocking(parsed: ParsedGraph) -> list[ValidationIssue]:
    """ERROR-severity issues only; WARNINGs are expected (rule-15 flags dynamo's stamped ``cache_read_tokens``)."""
    return [i for i in validate(parsed) if i.severity is ValidationSeverity.ERROR]


def _rec(
    *,
    ts: int,
    sid: str,
    input_tokens: int,
    output_tokens: int,
    hashes: list[int] | None = None,
) -> dict:
    """One ``dynamo.request.trace.v1`` ``request_end`` record; omit ``hashes`` for the virtual-hash fallback."""
    req: dict = {
        "request_id": f"r{ts}",
        "model": "m",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": 0,
    }
    if hashes is not None:
        req["replay"] = {
            "trace_block_size": 16,
            "input_length": input_tokens,
            "input_sequence_hashes": hashes,
        }
    return {
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": ts,
        "event_source": "dynamo",
        "agent_context": {"session_id": sid},
        "request": req,
    }


def _recorded_two_turns() -> list[dict[str, Any]]:
    """Two recorded replay turns where turn 2 extends turn 1's hash prefix."""
    return [
        _rec(ts=1000, sid="s1", input_tokens=32, output_tokens=8, hashes=[111, 222]),
        _rec(
            ts=2000,
            sid="s1",
            input_tokens=64,
            output_tokens=12,
            hashes=[111, 222, 333, 444],
        ),
    ]


@pytest.mark.parametrize(
    "fixture_name",
    [
        param("nested_2_level.jsonl.gz", id="nested_2_level"),
        param("nested_3_level.jsonl.gz", id="nested_3_level"),
        param("parallel_subagents.jsonl.gz", id="parallel_subagents"),
        param("parallel_two_root.jsonl.gz", id="parallel_two_root_multi_root"),
        param("mixed_turn.jsonl.gz", id="mixed_turn_tool_events"),
        param("tool_call_id_linkage.jsonl.gz", id="tool_call_id_linkage"),
    ],
)  # fmt: skip
def test_nested_fixture_output_has_no_validator_errors(fixture_name: str) -> None:
    """Nested/subagent/parallel/multi-root fixtures survive rule-1 cycles, rule-55 anchor shape and rule-56 edge endpoints."""
    parsed = from_dynamo_trace(FIXTURES / fixture_name)
    blocking = _blocking(parsed)
    assert blocking == [], blocking


@pytest.mark.parametrize(
    "name, records, expect_virtual_fallback_tag",
    [
        param(
            "linear_recorded.jsonl",
            _recorded_two_turns(),
            False,
            id="trie_lowering_on_recorded_replay_hashes",
        ),
        param(
            "linear_virtual.jsonl",
            [
                _rec(ts=1000, sid="s1", input_tokens=32, output_tokens=8),
                _rec(ts=2000, sid="s1", input_tokens=64, output_tokens=12),
            ],
            True,
            id="trie_lowering_on_virtual_hash_fallback",
        ),
        # Same records as the recorded case, pinned separately because the default
        # replay keeps the recorded edge delays: rule-54/57 must still pass.
        param(
            "linear_cadence.jsonl",
            _recorded_two_turns(),
            False,
            id="replayed_recorded_edge_delays",
        ),
    ],
)  # fmt: skip
def test_linear_trace_output_has_no_validator_errors(
    tmp_path: Path,
    name: str,
    records: list[dict[str, Any]],
    expect_virtual_fallback_tag: bool,
) -> None:
    """Single-session linear traces validate clean under both hash-lowering paths (defeats the adapter-tests-skip-validator trap)."""
    parsed = from_dynamo_trace(write_jsonl(tmp_path / name, records))
    if expect_virtual_fallback_tag:
        assert "virtual-hash-fallback" in parsed.traces[0].tags
    blocking = _blocking(parsed)
    assert blocking == [], blocking
