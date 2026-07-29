# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule 55: a first-token-anchored edge must carry its dispatch fallback and a real source."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.dataset.graph.models import StaticEdge
from aiperf.dataset.graph.validator import (
    ValidationIssue,
    _rule_55_first_token_anchor_shape,
    validate,
)
from tests.unit.dataset.graph.conftest import parsed_with, single_edge_graph


def rule_55_issues_via_validate(edge: StaticEdge) -> list[ValidationIssue]:
    """Rule-55 issues produced by the FULL validate() entrypoint, proving the rule is still wired in."""
    return [
        i
        for i in validate(parsed_with(single_edge_graph(edge)))
        if i.rule_id == "rule-55"
    ]


@pytest.mark.parametrize(
    "edge",
    [
        param(
            StaticEdge(
                source="a",
                target="b",
                delay_after_predecessor_first_token_us=1000.0,
            ),
            id="missing_dispatch_fallback",
        ),
        param(
            StaticEdge(
                source="a",
                target="b",
                delay_after_predecessor_us=1000.0,
                delay_after_predecessor_first_token_us=1000.0,
            ),
            id="combined_with_completion_anchor",
        ),
    ],
)  # fmt: skip
def test_malformed_first_token_edge_rejected(edge: StaticEdge) -> None:
    """Rule 55 rejects a first-token anchor without its delay_after_predecessor_start_us fallback, or paired with the completion anchor."""
    assert _rule_55_first_token_anchor_shape(single_edge_graph(edge))
    assert rule_55_issues_via_validate(edge), (
        "violating edge must yield rule-55 through validate() (wiring proof)"
    )


def test_first_token_from_start_source_rejected() -> None:
    """Rule 55: a START-sourced edge cannot be first-token-anchored, since START emits no tokens."""
    edge = StaticEdge(
        source="START",
        target="b",
        delay_after_predecessor_start_us=2000.0,
        delay_after_predecessor_first_token_us=1000.0,
    )
    issues = _rule_55_first_token_anchor_shape(single_edge_graph(edge))
    assert issues, "START-sourced first-token-anchored edge must produce an issue"
    assert all(i.rule_id == "rule-55" for i in issues)
    assert any("START" in i.message for i in issues)
    validate_issues = rule_55_issues_via_validate(edge)
    assert validate_issues, (
        "violating edge must yield rule-55 through validate() (wiring proof)"
    )
    assert any("START" in i.message for i in validate_issues)


def test_valid_first_token_edge_passes_full_validate() -> None:
    """Rule 55 accepts a first-token anchor alongside its dispatch fallback on a real source, both directly and via validate()."""
    edge = StaticEdge(
        source="a",
        target="b",
        delay_after_predecessor_start_us=3000.0,
        delay_after_predecessor_first_token_us=1000.0,
    )
    assert _rule_55_first_token_anchor_shape(single_edge_graph(edge)) == []
    assert rule_55_issues_via_validate(edge) == [], (
        "valid first-token edge must not trip rule-55 via validate()"
    )
