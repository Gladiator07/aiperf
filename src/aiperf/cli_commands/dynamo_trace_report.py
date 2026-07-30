# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI subcommand: `aiperf dynamo trace-report <path>`.

Aggregates Dynamo agent-trace metrics per session (`agent_context.session_id`)
and trace-wide.

Streams an `AgentTraceRecord` JSONL/JSONL.gz/segmented trace via
`dynamo.trace_reader.iter_session_records` -- the same shared pre-lowering fold
the graph adapter's chain parser consumes, so both agree on dedup identity, the
skip classes, and (via `resolve_parent`) which session is a given session's
parent. `request_end` records are grouped by `agent_context.session_id` (the
unit of work in the current `dynamo.request.trace.v1` schema), and percentile
aggregates for token counts, timings, kv_hit_rate, and queue_depth are emitted
in json/table/csv format.

Two views over the same fold:

* the DEFAULT trace-wide rollup (:class:`CorpusStats`) -- pooled percentiles
  over raw per-record samples plus replay-hash reuse facts, laid out like
  `aiperf analyze-trace` (metrics as rows, percentiles as columns);
* the per-session listing behind ``--per-session`` -- one row per session.

Corpus percentiles pool RAW samples rather than reducing the per-session
percentiles, because a median-of-medians is a different, weaker statistic that
cannot be corrected after the per-session reduction has run.

The replay block hashes drive a prefix analysis over the SAME shared accounting
the live replay path stamps onto the IR
(`segment_ir.prefix_cache.compute_causal_prefix_hits`): records are consumed in
ARRIVAL order (`request_received_ms`) and a leading block counts as a hit only
once the request that produced it has FINISHED, so the ceiling never credits a
block that did not physically exist yet. Reported alongside are the count of
blocks shared across sessions and the share of per-session hash entries that
global dedup removes. The recorded `kv_hit_rate` mean is printed next to the
theoretical rate so the two can be compared directly -- the remaining gap is
eviction plus routing, which an infinite shared cache does not model.

Replay-only records (no `agent_context`) carry no session identity and are
skipped with a counter, reported as a share of every record seen -- that share
is also the part of the capture the graph adapter never sees. Duplicated
`request_end` records (dynamo's dual file sinks can write the SAME record into
two files of one capture dir) are folded once and counted separately, matching
the chain parser's dedup identity.
"""

from __future__ import annotations

import csv as _csv
import io
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import orjson
from cyclopts import App, Parameter
from rich import box
from rich.console import Console
from rich.table import Table

from aiperf.common.finite import scrub_non_finite
from aiperf.dataset.graph.adapters.dynamo.trace_reader import (
    AgentTraceRecord,
    iter_session_records,
    resolve_parent,
)
from aiperf.dataset.graph.segment_ir.prefix_cache import (
    CausalRequest,
    compute_causal_prefix_hits,
)

OutFormat = Literal["json", "table", "csv"]

app = App(
    name="trace-report",
    help=(
        "Aggregate Dynamo agent-trace metrics. Streams `request_end` records, "
        "groups them by `agent_context.session_id` (`parent_session_id` gives "
        "the subagent hierarchy), and prints a trace-wide rollup: pooled "
        "percentiles for token counts, timings, kv_hit_rate and queue_depth, "
        "plus KV-block prefix reuse and a theoretical infinite-cache hit rate. "
        "Use `--per-session` for the one-row-per-session listing."
    ),
)


_NUMERIC_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "prefill_wait_time_ms",
    "prefill_time_ms",
    "ttft_ms",
    "total_time_ms",
    "avg_itl_ms",
    "kv_hit_rate",
    "kv_transfer_estimated_latency_ms",
    "queue_depth",
)

_PCT_STATS: tuple[str, ...] = (
    "count",
    "min",
    "p50",
    "p90",
    "p95",
    "p99",
    "max",
    "mean",
)


@dataclass(slots=True)
class _SessionAggregate:
    """In-memory accumulator for one `agent_context.session_id` group."""

    session_id: str
    """The session id this group aggregates."""
    parent_session_id: str | None = None
    """Parent session id (subagent hierarchy); None for root sessions."""
    parent_session_id_conflict: bool = False
    """True when records of this session disagree on their parent session."""
    request_count: int = 0
    """Number of `request_end` records folded into this session."""
    child_session_count: int = 0
    """Number of OTHER aggregated sessions whose parent is this session."""
    model_set: set[str] = field(default_factory=set)
    """Distinct model names seen (records with `model: null` contribute none)."""
    decode_workers: set[int] = field(default_factory=set)
    """Distinct decode worker ids seen."""
    prefill_workers: set[int] = field(default_factory=set)
    """Distinct prefill worker ids seen."""
    time_lo: int | None = None
    """Earliest `event_time_unix_ms` seen."""
    time_hi: int | None = None
    """Latest `event_time_unix_ms` seen."""
    metrics: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    """Raw per-record samples per numeric field, for percentile aggregation."""
    replay_records: int = 0
    """Number of records carrying replay (KV block-hash) metadata."""
    unique_hashes: set[int] = field(default_factory=set)
    """Distinct replay input-sequence block hashes seen."""


@dataclass(slots=True)
class _CorpusAggregate:
    """Trace-wide accumulator: pooled raw samples plus replay-hash reuse facts.

    Pooling happens HERE, over raw per-record samples, because a corpus
    percentile cannot be recovered from per-session percentiles after the fact
    (a median-of-medians is a different, weaker statistic).
    """

    metrics: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    """Raw per-record samples per numeric field, pooled across every session."""
    hash_first_owner: dict[int, str] = field(default_factory=dict)
    """First session id observed for each replay block hash."""
    shared_hashes: set[int] = field(default_factory=set)
    """Block hashes observed under more than one session id."""
    per_session_hash_entries: int = 0
    """Sum over sessions of that session's distinct-hash count."""
    causal_requests: list[CausalRequest] = field(default_factory=list)
    """Per-record blocks + recorded [start, end], for the causal hit accounting.

    Buffered rather than folded streaming: the hit rate needs the capture in
    ARRIVAL order, and file order is COMPLETION order (they differ under
    concurrency), so no streaming fold can produce it.
    """
    replay_records: int = 0
    """Records carrying replay metadata."""
    block_sizes: set[int] = field(default_factory=set)
    """Distinct `trace_block_size` values seen across replay records."""


@dataclass(slots=True)
class CorpusStats:
    """Trace-wide rollup over every `request_end` record with a session."""

    request_count: int
    """Total `request_end` records folded (sum over sessions)."""
    session_count: int
    """Distinct sessions aggregated."""
    metrics: dict[str, dict[str, float]]
    """Pooled percentiles per numeric field, over raw samples across sessions."""
    replay_records: int
    """Records carrying replay (KV block-hash) metadata."""
    distinct_hashes: int
    """Distinct replay block hashes across the whole trace."""
    shared_hashes: int
    """Block hashes seen under more than one session id."""
    cross_session_dedup_ratio: float
    """Fraction of per-session hash entries removed by global dedup (0.0-1.0)."""
    theoretical_hit_rate: float
    """Mean per-record infinite-cache hit rate (0.0-1.0)."""
    hit_rate_stats: dict[str, float]
    """Percentiles of the per-record theoretical hit rate."""
    block_sizes: list[int]
    """Distinct `trace_block_size` values; >1 means the trace mixes block sizes."""


@dataclass(slots=True)
class SessionTraceReport:
    """Per-session aggregation result for one Dynamo agent trace."""

    rows: list[dict[str, Any]]
    """Per-session aggregate dicts, sorted by session_id."""
    skipped_no_agent_context: int
    """`request_end` records skipped for lacking `agent_context` (replay-only)."""
    duplicate_records: int
    """Duplicated `request_end` records skipped (same session_id + request_id).

    Dynamo's dual file sinks can hold the SAME record twice in one capture dir;
    the dedup identity IS the chain parser's -- both run the same shared fold
    (`trace_reader.iter_session_records` / `trace_reader.record_identity`).
    """
    corpus: CorpusStats
    """Trace-wide rollup over the same records the per-session rows cover."""
    skipped_over_limit: int = 0
    """Records dropped because `limit` distinct sessions were already seen.

    Counted so the skip ratios stay honest: without this the denominator would
    silently exclude everything `--limit` discarded.
    """

    @property
    def total_records(self) -> int:
        """Every `request_end` record seen, across all skip classes."""
        return (
            self.corpus.request_count
            + self.skipped_no_agent_context
            + self.duplicate_records
            + self.skipped_over_limit
        )


def _percentiles(values: list[float]) -> dict[str, float]:
    """Compute count/min/p50/p90/p95/p99/max/mean. Empty input returns empty dict."""
    if not values:
        return {}
    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def pct(p: float) -> float:
        # Nearest-rank percentile: the 1-based rank is ceil(p/100 * n).
        return sorted_vals[max(0, math.ceil(p / 100.0 * n) - 1)]

    return {
        "count": float(n),
        "min": sorted_vals[0],
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
        "max": sorted_vals[-1],
        "mean": sum(sorted_vals) / n,
    }


def _record_parent(agg: _SessionAggregate, parent: str | None) -> None:
    """Track the session's parent link, flagging conflicting parent claims."""
    if parent is None:
        return
    if agg.parent_session_id is None:
        agg.parent_session_id = parent
    elif agg.parent_session_id != parent:
        agg.parent_session_id_conflict = True


def _record_workers(agg: _SessionAggregate, rec: AgentTraceRecord) -> None:
    """Fold model name and prefill/decode worker ids into the aggregate."""
    model = rec.request.model
    if model is not None:
        agg.model_set.add(model)
    worker = rec.request.worker
    if worker is None:
        return
    if worker.decode_worker_id is not None:
        agg.decode_workers.add(worker.decode_worker_id)
    if worker.prefill_worker_id is not None:
        agg.prefill_workers.add(worker.prefill_worker_id)


def _record_metrics(agg: _SessionAggregate, rec: AgentTraceRecord) -> None:
    """Fold the record's timestamps, numeric metrics, and replay hashes."""
    ts = rec.event_time_unix_ms
    agg.time_lo = ts if agg.time_lo is None else min(agg.time_lo, ts)
    agg.time_hi = ts if agg.time_hi is None else max(agg.time_hi, ts)

    for f in _NUMERIC_FIELDS:
        v = getattr(rec.request, f, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            agg.metrics[f].append(float(v))

    if rec.request.replay is not None:
        agg.replay_records += 1
        agg.unique_hashes.update(rec.request.replay.input_sequence_hashes)


def _fold_corpus(
    corpus: _CorpusAggregate, rec: AgentTraceRecord, sid: str, end_ms: int
) -> None:
    """Fold one record's raw metric samples and replay hashes into the corpus.

    Cross-session sharing facts are folded streaming (they are order-free). The
    per-record hit rate is NOT computed here: it needs the whole capture in
    ARRIVAL order under causal availability, so each record's blocks and its
    recorded [start, end] interval are buffered for `_build_corpus_stats`.
    """
    for f in _NUMERIC_FIELDS:
        v = getattr(rec.request, f, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            corpus.metrics[f].append(float(v))

    replay = rec.request.replay
    if replay is None:
        return
    corpus.replay_records += 1
    corpus.block_sizes.add(replay.trace_block_size)
    hashes = replay.input_sequence_hashes
    if not hashes:
        return

    # Dynamo stamps the record at completion, so `request_received_ms` is the
    # arrival. Fall back to the completion time when it is absent: the record
    # then has a zero-width interval and behaves like the order-only bound.
    start_ms = rec.request.request_received_ms
    corpus.causal_requests.append(
        CausalRequest(
            hash_ids=hashes,
            start=float(start_ms if start_ms is not None else end_ms),
            end=float(end_ms),
        )
    )

    for h in hashes:
        owner = corpus.hash_first_owner.get(h)
        if owner is None:
            corpus.hash_first_owner[h] = sid
        elif owner != sid:
            corpus.shared_hashes.add(h)


def _build_corpus_stats(
    corpus: _CorpusAggregate, aggs: dict[str, _SessionAggregate]
) -> CorpusStats:
    """Reduce the corpus accumulator to the serializable rollup."""
    per_session_entries = sum(len(a.unique_hashes) for a in aggs.values())
    distinct = len(corpus.hash_first_owner)
    dedup_ratio = 1.0 - (distinct / per_session_entries) if per_session_entries else 0.0
    hit_rates = [
        hit / len(req.hash_ids)
        for req, hit in zip(
            corpus.causal_requests,
            compute_causal_prefix_hits(corpus.causal_requests),
            strict=True,
        )
    ]
    return CorpusStats(
        request_count=sum(a.request_count for a in aggs.values()),
        session_count=len(aggs),
        metrics={f: _percentiles(vs) for f, vs in corpus.metrics.items()},
        replay_records=corpus.replay_records,
        distinct_hashes=distinct,
        shared_hashes=len(corpus.shared_hashes),
        cross_session_dedup_ratio=dedup_ratio,
        theoretical_hit_rate=(sum(hit_rates) / len(hit_rates) if hit_rates else 0.0),
        hit_rate_stats=_percentiles(hit_rates),
        block_sizes=sorted(corpus.block_sizes),
    )


def _count_children(aggs: dict[str, _SessionAggregate]) -> None:
    """Fold child-session counts onto each parent present in the aggregate set."""
    for agg in aggs.values():
        parent = agg.parent_session_id
        if parent is None or parent == agg.session_id:
            continue
        parent_agg = aggs.get(parent)
        if parent_agg is not None:
            parent_agg.child_session_count += 1


def _to_dict(agg: _SessionAggregate) -> dict[str, Any]:
    """Serialize a `_SessionAggregate` into a JSON-safe dict."""
    return {
        "session_id": agg.session_id,
        "parent_session_id": agg.parent_session_id,
        "parent_session_id_conflict": agg.parent_session_id_conflict,
        "child_session_count": agg.child_session_count,
        "request_count": agg.request_count,
        "models": sorted(agg.model_set),
        "decode_worker_count": len(agg.decode_workers),
        "prefill_worker_count": len(agg.prefill_workers),
        "decode_workers": sorted(agg.decode_workers),
        "prefill_workers": sorted(agg.prefill_workers),
        "time_range_ms": [agg.time_lo, agg.time_hi],
        "replay_records": agg.replay_records,
        "unique_replay_hashes": len(agg.unique_hashes),
        "metrics": {f: _percentiles(vs) for f, vs in agg.metrics.items()},
    }


@dataclass(slots=True)
class _SkipCounters:
    """Counts the two skip classes the shared fold reports through callbacks."""

    no_context: int = 0
    """Records with no `agent_context` (replay-only capture lines)."""

    duplicates: int = 0
    """Records folded away because a dual-sink capture wrote them twice."""

    def count_no_context(self, record: AgentTraceRecord) -> None:
        """Callback for `iter_session_records(on_no_context=...)`."""
        self.no_context += 1

    def count_duplicate(self, record: AgentTraceRecord) -> None:
        """Callback for `iter_session_records(on_duplicate=...)`."""
        self.duplicates += 1


def aggregate_by_session(
    path: str | Path,
    *,
    session_id: str | None = None,
    limit: int | None = None,
) -> SessionTraceReport:
    """Stream a Dynamo agent-trace and return per-session aggregates.

    Public-API library entry point. The CLI is a thin wrapper.

    Args:
        path: Path to `.jsonl`, `.jsonl.gz`, segmented prefix, or directory.
        session_id: When set, only records whose `agent_context.session_id`
            matches are read (pushed down to the reader's parse-time filter).
        limit: When set, stop accumulating new sessions once `limit` distinct
            session ids have been seen. Records belonging to already-seen
            sessions continue to accumulate; child-session counts only cover
            the accumulated set.

    Returns:
        A `SessionTraceReport` with per-session rows (sorted by session_id),
        the count of skipped context-less (replay-only) records, the count of
        skipped duplicate records, and the trace-wide `corpus` rollup.
    """
    aggs: dict[str, _SessionAggregate] = {}
    corpus = _CorpusAggregate()
    counters = _SkipCounters()
    skipped_over_limit = 0
    # The shared fold owns dedup and both skip classes, so this command and the
    # chain parser can never disagree on which records a capture contains.
    for ctx, rec in iter_session_records(
        path,
        session_id=session_id,
        on_no_context=counters.count_no_context,
        on_duplicate=counters.count_duplicate,
    ):
        if rec.event_type != "request_end" or rec.request is None:
            continue
        agg = aggs.get(ctx.session_id)
        if agg is None:
            if limit is not None and len(aggs) >= limit:
                skipped_over_limit += 1
                continue
            agg = aggs[ctx.session_id] = _SessionAggregate(session_id=ctx.session_id)
        agg.request_count += 1
        _record_parent(agg, resolve_parent(ctx))
        _record_workers(agg, rec)
        _record_metrics(agg, rec)
        _fold_corpus(corpus, rec, ctx.session_id, rec.event_time_unix_ms)
    _count_children(aggs)
    return SessionTraceReport(
        rows=[_to_dict(aggs[k]) for k in sorted(aggs)],
        skipped_no_agent_context=counters.no_context,
        duplicate_records=counters.duplicates,
        corpus=_build_corpus_stats(corpus, aggs),
        skipped_over_limit=skipped_over_limit,
    )


def _corpus_to_dict(c: CorpusStats) -> dict[str, Any]:
    """Serialize the corpus rollup into a JSON-safe dict."""
    return {
        "request_count": c.request_count,
        "session_count": c.session_count,
        "replay_records": c.replay_records,
        "distinct_hashes": c.distinct_hashes,
        "shared_hashes": c.shared_hashes,
        "cross_session_dedup_ratio": c.cross_session_dedup_ratio,
        "theoretical_hit_rate": c.theoretical_hit_rate,
        "hit_rate_stats": c.hit_rate_stats,
        "block_sizes": c.block_sizes,
        "metrics": c.metrics,
    }


def _format_json(report: SessionTraceReport) -> str:
    return orjson.dumps(
        scrub_non_finite(
            {
                "corpus": _corpus_to_dict(report.corpus),
                "sessions": report.rows,
                "skipped_no_agent_context": report.skipped_no_agent_context,
                "duplicate_records": report.duplicate_records,
                "skipped_over_limit": report.skipped_over_limit,
                "total_records": report.total_records,
            }
        ),
        option=orjson.OPT_INDENT_2,
    ).decode("utf-8")


def _format_csv(rows: list[dict[str, Any]]) -> str:
    """One row per session; columns are flat session facts plus per-metric percentiles."""
    buf = io.StringIO()
    base_cols = [
        "session_id",
        "parent_session_id",
        "parent_session_id_conflict",
        "child_session_count",
        "request_count",
        "models",
        "decode_worker_count",
        "prefill_worker_count",
        "time_range_ms_lo",
        "time_range_ms_hi",
        "replay_records",
        "unique_replay_hashes",
    ]
    pct_cols = [f"{f}_{stat}" for f in _NUMERIC_FIELDS for stat in _PCT_STATS]
    writer = _csv.writer(buf)
    writer.writerow(base_cols + pct_cols)
    for row in rows:
        time_lo, time_hi = row["time_range_ms"]
        flat = [
            row["session_id"],
            row["parent_session_id"] or "",
            row["parent_session_id_conflict"],
            row["child_session_count"],
            row["request_count"],
            ";".join(row["models"]),
            row["decode_worker_count"],
            row["prefill_worker_count"],
            time_lo if time_lo is not None else "",
            time_hi if time_hi is not None else "",
            row["replay_records"],
            row["unique_replay_hashes"],
        ]
        metrics = row["metrics"]
        for f in _NUMERIC_FIELDS:
            mvals = metrics.get(f, {})
            for stat in _PCT_STATS:
                flat.append(mvals.get(stat, ""))
        writer.writerow(flat)
    return buf.getvalue()


def _format_corpus(report: SessionTraceReport, console: Console) -> None:
    """Render the trace-wide rollup: headline facts, prefix reuse, metric table.

    Metrics are rows and percentiles are columns (transposed relative to the
    per-session listing), matching `aiperf analyze-trace`'s report shape.
    """
    c = report.corpus
    if not c.request_count:
        console.print("[dim](no request_end records with agent_context)[/dim]")
        return

    console.print()
    console.print("[bold]Dynamo Trace Report[/bold]")
    console.print(f"Sessions:         {c.session_count:,}")
    console.print(f"Requests:         {c.request_count:,}")
    console.print(
        f"Replay records:   {c.replay_records:,}"
        + (
            "  [dim](all)[/dim]"
            if c.replay_records == c.request_count
            else "  [yellow](some records fall back to virtual hashes)[/yellow]"
        )
    )
    if c.block_sizes:
        sizes = ", ".join(str(b) for b in c.block_sizes)
        warn = "  [yellow](mixed)[/yellow]" if len(c.block_sizes) > 1 else ""
        console.print(f"Block size:       {sizes}{warn}")
    console.print()
    console.print(f"Distinct blocks:  {c.distinct_hashes:,}")
    console.print(
        f"Shared blocks:    {c.shared_hashes:,}"
        f"  [dim]({_pct(c.shared_hashes, c.distinct_hashes)} seen in >1 session)[/dim]"
    )
    console.print(
        f"Cross-session dedup: {c.cross_session_dedup_ratio * 100:.1f}%"
        "  [dim](per-session hash entries removed by global dedup)[/dim]"
    )
    console.print(
        f"Theoretical hit rate: {c.theoretical_hit_rate:.4f}"
        "  [dim](infinite cache, prefix-only)[/dim]"
    )
    recorded = c.metrics.get("kv_hit_rate", {}).get("mean")
    if recorded is not None:
        console.print(
            f"Recorded kv_hit_rate: {recorded:.4f}"
            f"  [dim](mean; delta {recorded - c.theoretical_hit_rate:+.4f})[/dim]"
        )
    console.print()

    table = Table(title="Corpus Statistics", box=box.SIMPLE_HEAVY)
    table.add_column("Metric", justify="right", style="cyan", no_wrap=True)
    for stat in _PCT_STATS:
        table.add_column(stat, justify="right", style="green", no_wrap=True)

    ordered = [f for f in _NUMERIC_FIELDS if f in c.metrics]
    for f in ordered:
        vals = c.metrics[f]
        table.add_row(f, *[_fmt_num(vals[s]) for s in _PCT_STATS])
    if c.hit_rate_stats:
        table.add_row(
            "theoretical_hit_rate",
            *[_fmt_num(c.hit_rate_stats[s]) for s in _PCT_STATS],
        )
    console.print(table)


def _pct(part: int, whole: int) -> str:
    """Format `part` as a percentage of `whole`; empty whole reads as 0%."""
    return f"{(100.0 * part / whole) if whole else 0.0:.1f}%"


def _format_skips(report: SessionTraceReport, console: Console) -> None:
    """Print the skip counters as a share of every record seen."""
    total = report.total_records
    if report.skipped_no_agent_context:
        console.print(
            f"[dim](skipped {report.skipped_no_agent_context:,} of {total:,} "
            f"request_end records "
            f"({_pct(report.skipped_no_agent_context, total)}) without "
            "agent_context -- replay-only, invisible to the graph adapter)[/dim]"
        )
    if report.duplicate_records:
        console.print(
            f"[dim](skipped {report.duplicate_records:,} of {total:,} duplicate "
            f"request_end records ({_pct(report.duplicate_records, total)}) "
            "-- dual file sinks)[/dim]"
        )
    if report.skipped_over_limit:
        console.print(
            f"[yellow](--limit dropped {report.skipped_over_limit:,} of {total:,} "
            f"records ({_pct(report.skipped_over_limit, total)}) belonging to "
            "sessions past the cap; corpus stats cover the capped subset only)"
            "[/yellow]"
        )


def _format_table(rows: list[dict[str, Any]], console: Console) -> None:
    """Render a Rich table with one column-block per metric (p50/p95/mean)."""
    if not rows:
        console.print("[dim](no request_end records)[/dim]")
        return

    table = Table(
        show_header=True,
        header_style="bold magenta",
        box=box.SIMPLE_HEAVY,
        title="Dynamo trace aggregate",
    )
    table.add_column("session_id", style="cyan", overflow="ellipsis", no_wrap=True)
    table.add_column("parent", style="yellow", overflow="ellipsis", no_wrap=True)
    table.add_column("requests", justify="right")
    table.add_column("children", justify="right")
    table.add_column("models", overflow="ellipsis", no_wrap=True)
    table.add_column("decode_w", justify="right")
    table.add_column("prefill_w", justify="right")
    metric_columns = (
        ("ttft_ms", "p50"),
        ("ttft_ms", "p95"),
        ("total_time_ms", "p50"),
        ("total_time_ms", "p95"),
        ("kv_hit_rate", "mean"),
        ("prefill_wait_time_ms", "p95"),
        ("queue_depth", "p95"),
    )
    for f, stat in metric_columns:
        table.add_column(f"{f}.{stat}", justify="right")
    table.add_column("replay/hashes", justify="right")

    for row in rows:
        models = ",".join(row["models"])
        cells = [
            row["session_id"],
            (row["parent_session_id"] or "-")
            + (" [red](mixed)[/red]" if row["parent_session_id_conflict"] else ""),
            str(row["request_count"]),
            str(row["child_session_count"]),
            models,
            str(row["decode_worker_count"]),
            str(row["prefill_worker_count"]),
        ]
        for f, stat in metric_columns:
            v = row["metrics"].get(f, {}).get(stat)
            cells.append("-" if v is None else _fmt_num(v))
        cells.append(f"{row['replay_records']}/{row['unique_replay_hashes']}")
        table.add_row(*cells)
    console.print(table)


def _fmt_num(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.4f}"


@app.default
def dynamo_trace_report(
    path: Annotated[
        Path,
        Parameter(
            help=(
                "Path to a Dynamo agent-trace `.jsonl`, `.jsonl.gz`, segmented "
                "prefix, or directory of segments."
            )
        ),
    ],
    *,
    out_format: Annotated[
        Literal["json", "table", "csv"],
        Parameter(
            name="--format",
            help="Output format. Default: table.",
        ),
    ] = "table",
    session_id: Annotated[
        str | None,
        Parameter(
            name="--session-id",
            help="Restrict to records matching this agent_context.session_id.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        Parameter(
            name="--limit",
            help="Stop accumulating new sessions once N distinct session ids are seen.",
        ),
    ] = None,
    per_session: Annotated[
        bool,
        Parameter(
            name="--per-session",
            help=(
                "Print the per-session listing (one row per session) instead of "
                "the trace-wide rollup. Ignored for json/csv."
            ),
        ),
    ] = False,
    output_file: Annotated[
        Path | None,
        Parameter(
            name="--output-file",
            help="Also write the full report as JSON to this path.",
        ),
    ] = None,
) -> None:
    """Aggregate Dynamo agent-trace metrics per agent_context.session_id."""
    report = aggregate_by_session(path, session_id=session_id, limit=limit)

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(_format_json(report), encoding="utf-8")

    if out_format == "json":
        sys.stdout.write(_format_json(report))
        sys.stdout.write("\n")
        return
    if out_format == "csv":
        sys.stdout.write(_format_csv(report.rows))
        total = report.total_records
        if report.skipped_no_agent_context:
            sys.stderr.write(
                f"skipped {report.skipped_no_agent_context} of {total} request_end "
                f"records ({_pct(report.skipped_no_agent_context, total)}) "
                "without agent_context (replay-only)\n"
            )
        if report.duplicate_records:
            sys.stderr.write(
                f"skipped {report.duplicate_records} of {total} duplicate "
                f"request_end records ({_pct(report.duplicate_records, total)}) "
                "(dual file sinks)\n"
            )
        return
    # The corpus table is a fixed 9 columns, so pin it like `analyze-trace`.
    # The per-session listing is 15 columns wide and only readable on a real
    # terminal, so let Rich size that one to the actual width.
    if per_session:
        console = Console()
        _format_table(report.rows, console)
    else:
        console = Console(width=120)
        _format_corpus(report, console)
    _format_skips(report, console)
    if output_file is not None:
        console.print(f"Report saved to {output_file}")


__all__ = [
    "CorpusStats",
    "SessionTraceReport",
    "aggregate_by_session",
    "app",
    "dynamo_trace_report",
]
