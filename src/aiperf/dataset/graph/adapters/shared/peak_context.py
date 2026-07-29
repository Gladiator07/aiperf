# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-trace PEAK context-length helpers for the recorded-trace adapters.

A later filter-then-cap trace selection pass drops traces whose peak context
(input + output tokens on the largest single request) exceeds
``--max-context-length``. These pure functions compute that peak straight off
each adapter's recorded schema -- no graph build, no tokenization -- so the
selector can screen a corpus cheaply.

The helper mirrors the token accounting the trie builder already applies, so
the screened peak matches the value the built graph would carry:

- dynamo: :func:`dynamo_tree_peak_context` mirrors
  :func:`~aiperf.dataset.graph.adapters.dynamo.trie_lowering.dynamo_trie_nodes`'s
  per-record token read (``replay.input_length`` else ``input_tokens`` else 1,
  plus ``output_tokens`` or 0). ``max_osl`` does NOT cap dynamo output.
"""

from __future__ import annotations

from collections.abc import Iterable

from aiperf.dataset.graph.adapters.dynamo.trace_reader import AgentTraceRecord


def dynamo_tree_peak_context(records_or_tree: Iterable[AgentTraceRecord]) -> int:
    """Peak ``input_length + output_tokens`` over a dynamo session-tree's records.

    ``records_or_tree`` is any iterable of :class:`AgentTraceRecord` making up a
    tree (a root session plus its ``parent_session_id`` descendants). Each
    record's input length is read exactly as the trie lowering reads it:
    ``request.replay.input_length`` when replay metadata is present, else
    ``request.input_tokens``, else ``1``; output uses ``request.output_tokens``
    or ``0``. ``max_osl`` does NOT cap dynamo output. Returns ``0`` for an empty
    iterable.
    """
    peak = 0
    for record in records_or_tree:
        req = record.request
        if req is not None and req.replay is not None:
            input_length = int(req.replay.input_length)
        elif req is not None and req.input_tokens:
            input_length = int(req.input_tokens)
        else:
            input_length = 1
        output_tokens = (
            int(req.output_tokens) if req is not None and req.output_tokens else 0
        )
        peak = max(peak, input_length + output_tokens)
    return peak


__all__ = [
    "dynamo_tree_peak_context",
]
