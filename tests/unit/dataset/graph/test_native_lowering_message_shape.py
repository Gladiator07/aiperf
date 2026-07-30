# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Message-shape validation is shared by both lowering paths.

``_message_item_token`` (node payloads) and ``_delta_messages`` (conversation
writer deltas) accept the same authored ``{"role", "content"}`` dict. The checks
used to be copy-pasted and had already drifted in error text; these tests pin
that both routes go through ``_validate_message_role_shape`` so a future change
to one cannot silently diverge from the other.
"""

from __future__ import annotations

from typing import Any

import pytest
from pytest import param

from aiperf.dataset.graph import native_lowering
from aiperf.dataset.graph.models import LlmNode
from aiperf.dataset.graph.native_lowering import (
    _LoweringPlan,
    _message_item_token,
    _validate_message_role_shape,
)

_LOC = "graph.nodes.n1.prompt"


def _plan() -> _LoweringPlan:
    return _LoweringPlan()


@pytest.mark.parametrize(
    "item",
    [
        param({"content": "hi"}, id="role_missing"),
        param({"role": "", "content": "hi"}, id="role_empty"),
        param({"role": 7, "content": "hi"}, id="role_not_a_string"),
        param({"role": None, "content": "hi"}, id="role_none"),
    ],
)  # fmt: skip
def test_validate_rejects_bad_role(item: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError, match="non-empty 'role' string"):
        _validate_message_role_shape(_LOC, item)


def test_validate_rejects_extra_keys_and_names_them_sorted() -> None:
    with pytest.raises(NotImplementedError) as exc_info:
        _validate_message_role_shape(
            _LOC, {"role": "user", "content": "hi", "z": 1, "name": "n"}
        )
    assert "['name', 'z']" in str(exc_info.value)


def test_validate_accepts_role_only_and_returns_the_role() -> None:
    assert _validate_message_role_shape(_LOC, {"role": "assistant"}) == "assistant"


def test_message_item_token_routes_through_the_shared_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def _spy(loc: str, item: dict[str, Any]) -> str:
        calls.append(item)
        return "user"

    monkeypatch.setattr(native_lowering, "_validate_message_role_shape", _spy)
    _message_item_token(
        _LOC, "n1", {"role": "user", "content": "hi"}, plan=_plan(), trace=None
    )
    assert calls == [{"role": "user", "content": "hi"}]


def test_delta_messages_routes_through_the_shared_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def _spy(loc: str, item: dict[str, Any]) -> str:
        calls.append(item)
        return "user"

    monkeypatch.setattr(native_lowering, "_validate_message_role_shape", _spy)
    writer = LlmNode(prompt=[{"role": "user", "content": "hi"}], output="o")
    out = native_lowering._delta_messages("w1", writer, "c", plan=_plan(), trace=None)
    assert calls == [{"role": "user", "content": "hi"}]
    assert out == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "item",
    [
        param({"content": "hi"}, id="role_missing"),
        param({"role": "user", "content": "hi", "name": "n"}, id="extra_key"),
    ],
)  # fmt: skip
def test_both_paths_raise_the_same_message_for_the_same_bad_item(
    item: dict[str, Any],
) -> None:
    """Error text is unified: the two sites had drifted before extraction."""
    with pytest.raises(NotImplementedError) as token_exc:
        _message_item_token(_LOC, "n1", item, plan=_plan(), trace=None)
    writer = LlmNode(prompt=[item], output="o")
    with pytest.raises(NotImplementedError) as delta_exc:
        native_lowering._delta_messages("n1", writer, "c", plan=_plan(), trace=None)
    token_tail = str(token_exc.value).split(": ", 1)[1]
    delta_tail = str(delta_exc.value).split(": ", 1)[1]
    assert token_tail == delta_tail
