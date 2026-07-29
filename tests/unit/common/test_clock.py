# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The AIPerf clock abstraction: protocol conformance, unit conversions, and VirtualClock deadline/cancellation bookkeeping."""

import asyncio

import pytest
from pytest import param

from aiperf.common.clock import AIPerfClock, VirtualClock, WallClock


@pytest.mark.parametrize(
    "clock_cls",
    [
        param(WallClock, id="wallclock"),
        param(VirtualClock, id="virtualclock"),
    ],
)  # fmt: skip
def test_clock_satisfies_protocol(clock_cls: type) -> None:
    """Both clock implementations are runtime-checkable AIPerfClock instances."""
    assert isinstance(clock_cls(), AIPerfClock)


def test_unit_conversions_share_the_ns_layer() -> None:
    """now(), now_ms(), and now_ns() are all derived from the same ns counter."""
    clock = VirtualClock()
    clock._now_ns = 2_500_000_000  # 2.5s
    assert clock.now_ns() == 2_500_000_000
    assert clock.now() == pytest.approx(2.5)
    assert clock.now_ms() == pytest.approx(2_500.0)


@pytest.mark.asyncio
async def test_wallclock_nonpositive_sleep_is_immediate() -> None:
    """Zero and negative wall-clock sleeps return immediately instead of raising or hanging."""
    clock = WallClock()
    await clock.sleep_ns(0)
    await clock.sleep_ns(-5)
    await clock.sleep(-1.0)


@pytest.mark.asyncio
async def test_virtualclock_advance_wakes_crossed_sleeper() -> None:
    """Advancing sim time across a parked sleeper's deadline wakes it at exactly that deadline."""
    clock = VirtualClock()
    woke_at: list[int] = []

    async def sleeper() -> None:
        await clock.sleep_ns(1_000)
        woke_at.append(clock.now_ns())

    task = asyncio.ensure_future(sleeper())
    await asyncio.sleep(0)  # let the sleeper park
    assert clock.has_waiters()
    assert clock.peek_min_waiter_ns() == 1_000

    await clock.advance_to(1_000)
    await task
    assert woke_at == [1_000]
    assert not clock.has_waiters()


@pytest.mark.asyncio
async def test_virtualclock_advance_is_monotonic() -> None:
    """Backwards and equal advances are silently ignored, so sim time never regresses."""
    clock = VirtualClock()
    await clock.advance_to(5_000)
    assert clock.now_ns() == 5_000
    await clock.advance_to(4_000)
    assert clock.now_ns() == 5_000
    await clock.advance_to(5_000)
    assert clock.now_ns() == 5_000


@pytest.mark.asyncio
async def test_virtualclock_fast_path_for_already_crossed_deadline() -> None:
    """A deadline already in the past returns without ever parking a waiter."""
    clock = VirtualClock()
    await clock.advance_to(10_000)
    await clock.sleep_until_ns(5_000)
    assert not clock.has_waiters()


@pytest.mark.asyncio
async def test_virtualclock_wakes_in_deadline_then_insertion_order() -> None:
    """Sleepers wake ordered by deadline, and ties break by registration order."""
    clock = VirtualClock()
    order: list[str] = []

    async def sleeper(name: str, deadline_ns: int) -> None:
        await clock.sleep_until_ns(deadline_ns)
        order.append(name)

    # Park three sleepers: two share a deadline (must wake in registration
    # order), one is later.
    t_a = asyncio.ensure_future(sleeper("a", 1_000))
    await asyncio.sleep(0)
    t_b = asyncio.ensure_future(sleeper("b", 1_000))
    await asyncio.sleep(0)
    t_c = asyncio.ensure_future(sleeper("c", 2_000))
    await asyncio.sleep(0)

    assert clock.peek_min_waiter_ns() == 1_000

    # One advance crossing both 1_000 deadlines wakes a then b (insertion order).
    await clock.advance_to(1_500)
    await asyncio.gather(t_a, t_b)
    assert order == ["a", "b"]

    await clock.advance_to(2_000)
    await t_c
    assert order == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_virtualclock_on_waiter_parked_callback_fires() -> None:
    """The on-waiter-parked hook fires exactly once when a sleeper parks."""
    clock = VirtualClock()
    parked: list[int] = []
    clock.set_on_waiter_parked(lambda: parked.append(1))

    async def sleeper() -> None:
        await clock.sleep_ns(500)

    task = asyncio.ensure_future(sleeper())
    await asyncio.sleep(0)
    assert parked == [1]

    await clock.advance_to(500)
    await task


@pytest.mark.asyncio
async def test_virtualclock_peek_returns_none_when_idle() -> None:
    """An idle clock reports no waiters and no minimum deadline."""
    clock = VirtualClock()
    assert clock.peek_min_waiter_ns() is None
    assert not clock.has_waiters()


@pytest.mark.asyncio
async def test_wallclock_nonpositive_sleep_yields_to_event_loop() -> None:
    """C4: a tight loop of non-positive wall-clock sleeps must not starve a concurrent task."""
    # The protocol docstring promises asyncio.sleep semantics, which yield to
    # the event loop exactly once even for non-positive durations.
    clock = WallClock()
    progress: list[int] = []

    async def side_task() -> None:
        for i in range(5):
            progress.append(i)
            await asyncio.sleep(0)

    task = asyncio.ensure_future(side_task())
    for _ in range(10):
        await clock.sleep_ns(0)
        await clock.sleep_ns(-5)
        await clock.sleep_until_ns(clock.now_ns() - 1_000)
    await task
    assert progress == [0, 1, 2, 3, 4]


@pytest.mark.asyncio
async def test_virtualclock_nonpositive_and_crossed_sleeps_yield_to_event_loop() -> (
    None
):
    """C4: the VirtualClock zero-duration and already-crossed fast paths must yield once rather than return synchronously."""
    clock = VirtualClock()
    await clock.advance_to(10_000)
    progress: list[int] = []

    async def side_task() -> None:
        for i in range(3):
            progress.append(i)
            await asyncio.sleep(0)

    task = asyncio.ensure_future(side_task())
    for _ in range(5):
        await clock.sleep_ns(0)
        await clock.sleep_until_ns(5_000)  # already crossed
    await task
    assert progress == [0, 1, 2]
    assert not clock.has_waiters()


@pytest.mark.asyncio
async def test_virtualclock_cancelled_sleeper_is_reaped() -> None:
    """C5: cancelling a parked sleeper removes its phantom deadline from the waiter set."""
    # Otherwise a driver pump could fast-forward sim time to a deadline that
    # nobody is waiting on.
    clock = VirtualClock()
    task = asyncio.ensure_future(clock.sleep_until_ns(1_000))
    await asyncio.sleep(0)  # let the sleeper park
    assert clock.has_waiters()
    assert clock.peek_min_waiter_ns() == 1_000

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not clock.has_waiters()
    assert clock.peek_min_waiter_ns() is None


@pytest.mark.asyncio
async def test_virtualclock_cancelled_sleeper_does_not_mask_live_waiter() -> None:
    """C5: a cancelled earlier deadline is neither reported by peek nor allowed to disturb a live later waiter."""
    clock = VirtualClock()
    dead = asyncio.ensure_future(clock.sleep_until_ns(1_000))
    await asyncio.sleep(0)
    woke_at: list[int] = []

    async def live_sleeper() -> None:
        await clock.sleep_until_ns(2_000)
        woke_at.append(clock.now_ns())

    live = asyncio.ensure_future(live_sleeper())
    await asyncio.sleep(0)

    dead.cancel()
    with pytest.raises(asyncio.CancelledError):
        await dead

    assert clock.peek_min_waiter_ns() == 2_000
    # Advancing across the dead entry's deadline must not error or wake it.
    await clock.advance_to(2_000)
    await live
    assert woke_at == [2_000]
    assert not clock.has_waiters()
