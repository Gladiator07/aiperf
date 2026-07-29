# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every non-weka graph format takes the in-process interned drain, never the weka worker-pool trie drain."""

from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.dataset.graph.parser import parse_native
from aiperf.dataset.graph.segment_ir.store_builder import (
    graph_carries_assembly_slots,
)
from aiperf.dataset.graph.store_build import GraphStoreBuilder
from aiperf.dataset.graph_segment_unified_store import GraphSegmentUnifiedClient

SLOT_GRAPH = """
graph:
  nodes:
    plan:
      prompt: [{role: user, content: "Make a plan."}]
      output: plan_out
    review:
      prompt:
        - role: user
          content: ["Review this plan: ", "@plan_out"]
      output: review_out
  edges:
    - {source: START, target: plan}
    - {source: plan, target: review}
    - {source: review, target: END}
traces:
  - id: t1
"""

STATIC_GRAPH = """
graph:
  nodes:
    plan:
      prompt: [{role: user, content: "Make a plan."}]
      output: plan_out
  edges:
    - {source: START, target: plan}
    - {source: plan, target: END}
traces:
  - id: t1
"""


def _parse(tmp_path: Path, yaml_text: str) -> tuple[Path, Any]:
    p = tmp_path / "workload.yaml"
    p.write_text(yaml_text)
    return p, parse_native(p)


def _interned_stub() -> SimpleNamespace:
    """A minimal GraphStoreBuilder self with the real interned-drain helpers bound and a weka trie drain that fails loudly if reached."""
    stub = SimpleNamespace(
        run=SimpleNamespace(benchmark_id="bench"),
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        _sidecar_path=None,
    )
    stub._build_interned_unified_store = MethodType(
        GraphStoreBuilder._build_interned_unified_store, stub
    )
    stub._write_graph_sidecar = MethodType(GraphStoreBuilder._write_graph_sidecar, stub)

    async def _fail_trie(payloads: Any, base_path: Path) -> None:
        raise AssertionError("non-weka graph must not take the weka trie payload drain")

    stub._build_graph_store_streaming_trie = _fail_trie
    return stub


@pytest.mark.parametrize(
    "yaml_text,expected",
    [
        param(SLOT_GRAPH, True, id="response_slot_reference"),
        param(STATIC_GRAPH, False, id="no_slot_reference"),
    ],
)  # fmt: skip
def test_graph_carries_assembly_slots(
    tmp_path: Path, yaml_text: str, expected: bool
) -> None:
    """A graph carries assembly slots exactly when some prompt references another node's output."""
    _, parsed = _parse(tmp_path, yaml_text)
    assert graph_carries_assembly_slots(parsed) is expected


@pytest.mark.asyncio
async def test_build_graph_store_streaming_slot_graph_takes_interned_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot-carrying native parse drains through the interned builder, persisting the slot envelope and returning the SAME parse."""
    from aiperf.dataset.graph import workload_detect

    graph_path, parsed = _parse(tmp_path, SLOT_GRAPH)
    monkeypatch.setattr(
        workload_detect, "parse_graph_workload", lambda run, path: parsed
    )
    stub = _interned_stub()

    catalog, returned = await GraphStoreBuilder._build_graph_store_streaming(
        stub, graph_path, tmp_path, "native"
    )

    assert returned is parsed
    assert set(catalog) == {"t1"}
    with GraphSegmentUnifiedClient(tmp_path, "bench").open() as client:
        review_bytes = client.get_node_envelope(
            "t1", catalog["t1"]["review"], "profiling"
        )
        plan_bytes = client.get_node_envelope("t1", catalog["t1"]["plan"], "profiling")
    assert review_bytes is not None and plan_bytes is not None
    # The dynamic-slot envelopes only the interned drain persists: the reader's
    # composed message with the plan node's response slot, and the producer's
    # capture flag.
    review_envelope = orjson.loads(review_bytes)
    assert review_envelope["items"] == [
        {
            "m": {
                "role": "user",
                "parts": [
                    {"t": "Review this plan: "},
                    {"sv": catalog["t1"]["plan"]},
                ],
            }
        }
    ]
    assert orjson.loads(plan_bytes).get("capture") is True


@pytest.mark.asyncio
async def test_build_graph_store_streaming_static_graph_takes_interned_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot-free native parse ALSO takes the interned drain, not just slot-carrying graphs."""
    from aiperf.dataset.graph import workload_detect

    graph_path, parsed = _parse(tmp_path, STATIC_GRAPH)
    monkeypatch.setattr(
        workload_detect, "parse_graph_workload", lambda run, path: parsed
    )
    stub = _interned_stub()

    catalog, returned = await GraphStoreBuilder._build_graph_store_streaming(
        stub, graph_path, tmp_path, "native"
    )

    assert returned is parsed
    assert set(catalog) == {"t1"}
    # The interned store the worker opens carries the plain node's envelope.
    with GraphSegmentUnifiedClient(tmp_path, "bench").open() as client:
        plan_bytes = client.get_node_envelope("t1", catalog["t1"]["plan"], "profiling")
    assert plan_bytes is not None
