# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule 54: an edge's end-anchored and start-anchored delays are mutually exclusive."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.dataset.graph.models import StaticEdge
from aiperf.dataset.graph.validator import (
    _rule_54_edge_delay_exclusivity,
    validate,
)
from tests.unit.dataset.graph.conftest import parsed_with, single_edge_graph


def test_edge_with_both_delay_fields_rejected() -> None:
    """Rule 54: one edge cannot carry both delay_after_predecessor_us and delay_after_predecessor_start_us."""
    edge = StaticEdge(
        source="a",
        target="b",
        delay_after_predecessor_us=1000.0,
        delay_after_predecessor_start_us=1000.0,
    )
    assert _rule_54_edge_delay_exclusivity(single_edge_graph(edge))
    # T1-M1: the rule must also surface through the full validate() entrypoint,
    # not just the direct rule call (adapter-tests-skip-validator trap).
    assert any(
        i.rule_id == "rule-54" for i in validate(parsed_with(single_edge_graph(edge)))
    ), "rule-54 must surface end-to-end via validate()"


@pytest.mark.parametrize(
    "kwargs",
    [
        param({"delay_after_predecessor_us": 1000.0}, id="end_anchored_only"),
        param({"delay_after_predecessor_start_us": 1000.0}, id="start_anchored_only"),
        param({}, id="no_delay"),
    ],
)  # fmt: skip
def test_edge_with_single_delay_field_passes(kwargs: dict[str, float]) -> None:
    """Rule 54 stays silent when at most one of the two anchors is set."""
    edge = StaticEdge(source="a", target="b", **kwargs)
    assert _rule_54_edge_delay_exclusivity(single_edge_graph(edge)) == []


def test_start_sourced_start_anchored_edge_rejected() -> None:
    """Rule 54: a START-sourced edge cannot be start-anchored."""
    # The START pseudo-node never dispatches, so a delay measured from its
    # dispatch has nothing to anchor to and the target is silently orphaned.
    edge = StaticEdge(
        source="START", target="b", delay_after_predecessor_start_us=1000.0
    )
    issues = _rule_54_edge_delay_exclusivity(single_edge_graph(edge))
    assert issues, "START-sourced start-anchored edge must produce an issue"
    assert all(i.rule_id == "rule-54" for i in issues)
    assert any("START" in i.message for i in issues)


def test_start_sourced_min_start_delay_only_passes() -> None:
    """Rule 54 accepts min_start_delay_us on a START-sourced edge: that is the sanctioned absolute offset from trace start."""
    edge = StaticEdge(source="START", target="b", min_start_delay_us=1000.0)
    assert _rule_54_edge_delay_exclusivity(single_edge_graph(edge)) == []
