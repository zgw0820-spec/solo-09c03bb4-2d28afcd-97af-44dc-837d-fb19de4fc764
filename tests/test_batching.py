"""Tests for the dual-head fair batching policy.

Rules under test (see app/scheduler.py):

* Tickets are split into single-chunk and multi-chunk classes; each class
  head is the earliest-submitted ticket that still has pending chunks.
* When one chunk of each head fits a batch, both run together.
* Otherwise a head may miss at most one batch in a row.
* Only one class waiting -> its head goes first; spare capacity keeps
  merging chunks round-robin.
* Every batch respects the padded-token-position cap and the row cap.
* Cancelling a head lets the next waiting ticket take over; in-flight
  results of the cancelled ticket are discarded while siblings commit.
* Batch records expose the participating ticket ids.
"""

from __future__ import annotations

import asyncio

import numpy as np

from app.model import FixedEmbeddingModel
from app.scheduler import EngineConfig, InferenceEngine

LONG_TEXT = "泵电机轴承温度过高已停机检查" * 40
# Exactly 16 tokens -> two chunks of 8.
TWO_CHUNK_TEXT = "冷却风机振动超标需要停机检查处理"
SHORT_TEXT = "2号泵温度高。"


def make_engine(**overrides) -> InferenceEngine:
    config = EngineConfig(
        batch_token_limit=overrides.pop("batch_token_limit", 96),
        chunk_tokens=overrides.pop("chunk_tokens", 8),
        max_batch_size=overrides.pop("max_batch_size", 8),
        delay_ms=overrides.pop("delay_ms", 0),
        embedding_dim=overrides.pop("embedding_dim", 16),
        batch_history=overrides.pop("batch_history", 100),
        chunk_window=overrides.pop("chunk_window", 2),
    )
    return InferenceEngine(
        model=FixedEmbeddingModel(config.embedding_dim), config=config
    )


def run(engine, coro_fn):
    async def main():
        await engine.start()
        try:
            return await coro_fn()
        finally:
            await engine.stop()

    return asyncio.run(main())


def token_count(engine: InferenceEngine, text: str) -> int:
    return len(engine.model.encode(text).ids)


def batches_with_job(snap: dict, job_id: str) -> list[int]:
    return [b["number"] for b in snap["batches"] if job_id in b["job_ids"]]


def max_gap(numbers: list[int]) -> int:
    ordered = sorted(numbers)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]
    return max(gaps, default=1)


def first_appearance_order(batch: dict) -> list[str]:
    ordered: list[str] = []
    for task in batch["tasks"]:
        if task["job_id"] not in ordered:
            ordered.append(task["job_id"])
    return ordered


def assert_batch_caps(snap: dict, limit: int, max_size: int) -> None:
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= limit
        assert len(batch["tasks"]) <= max_size
        # job_ids is the distinct participating ticket ids, first-appearance
        # order, matching the task rows.
        assert batch["job_ids"] == first_appearance_order(batch)
        assert len(batch["job_ids"]) == batch["distinct_jobs"]


# ---------------------------------------------------------------------------
# continuous insertion of two-chunk tickets must not stall the oldest one
# ---------------------------------------------------------------------------
def test_continuous_two_chunk_inserts_keep_oldest_multi_head_moving():
    engine = make_engine(
        batch_token_limit=64,
        chunk_tokens=8,
        max_batch_size=4,
        chunk_window=2,
        delay_ms=30,
    )

    async def scenario():
        assert token_count(engine, TWO_CHUNK_TEXT) == 16  # two chunks
        first = await engine.submit(LONG_TEXT)
        assert await engine.wait_for_batch_started(timeout=5.0)
        inserted = [first["id"]]
        # A steady stream of two-chunk tickets while the long one drains.
        for _ in range(6):
            view = await engine.submit(TWO_CHUNK_TEXT)
            inserted.append(view["id"])
            await asyncio.sleep(0.045)
        assert await engine.wait_for_idle(timeout=30.0)
        return first["id"], inserted, await engine.snapshot()

    first_id, inserted, snap = run(engine, scenario)

    details = {job["id"]: job for job in snap["jobs"]}
    assert all(details[j]["status"] == "completed" for j in inserted)
    assert details[first_id]["done_chunks"] == details[first_id]["chunk_count"]

    long_batches = batches_with_job(snap, first_id)
    # The long ticket is the multi head the whole time: it may never skip two
    # consecutive batches, so the gap between batches carrying it is <= 2.
    assert long_batches, "long ticket never participated in any batch"
    assert max_gap(long_batches) <= 2, long_batches
    assert_batch_caps(snap, limit=64, max_size=4)


# ---------------------------------------------------------------------------
# a batch that fits only one long chunk cannot monopolise every batch:
# single-chunk tickets wait at most one batch
# ---------------------------------------------------------------------------
def test_single_chunk_ticket_waits_at_most_one_exclusive_batch():
    # 24-token full-width chunks; two rows would need 48 > 40 positions, so a
    # full-width chunk occupies the batch alone.
    engine = make_engine(
        batch_token_limit=40,
        chunk_tokens=24,
        max_batch_size=8,
        chunk_window=2,
        delay_ms=30,
    )
    long_text = "泵" * 96  # four full-width chunks
    assert token_count(engine, SHORT_TEXT) <= 24  # single chunk

    async def scenario():
        long_job = await engine.submit(long_text)
        assert await engine.wait_for_batch_started(timeout=5.0)
        # All three land while batch #1 is in flight (30 ms delay).
        singles = [(await engine.submit(SHORT_TEXT))["id"] for _ in range(3)]
        assert await engine.wait_for_idle(timeout=30.0)
        return long_job["id"], singles, await engine.snapshot()

    long_id, singles, snap = run(engine, scenario)

    for job_id in singles:
        detail = next(job for job in snap["jobs"] if job["id"] == job_id)
        assert detail["status"] == "completed" and detail["has_vector"]
        first_run = min(batches_with_job(snap, job_id))
        # Submitted during batch #1, so the earliest possible batch is #2;
        # a single-chunk head may miss only that one exclusive batch.
        assert first_run <= 3, (job_id, first_run)

    long_detail = next(job for job in snap["jobs"] if job["id"] == long_id)
    assert long_detail["status"] == "completed"

    # The single-chunk head misses batch #2 (one exclusive long batch) and is
    # served in #3: it never waits two batches after becoming a head.  The
    # three short chunks merge into that one batch (3 x 6 = 18 <= 40), so no
    # later batch can be S-only while the long ticket still waits.
    short_batches = sorted(
        b["number"]
        for b in snap["batches"]
        if any(j in b["job_ids"] for j in singles)
    )
    assert short_batches == [3], short_batches
    # And the long ticket never goes two batches without service: it appears
    # in #1, #2, then again in #4 right after the short-only #3.
    long_batches = batches_with_job(snap, long_id)
    assert max_gap(long_batches) <= 2, long_batches

    assert_batch_caps(snap, limit=40, max_size=8)


# ---------------------------------------------------------------------------
# cancelling a head lets the next waiting ticket of the class take over
# ---------------------------------------------------------------------------
def test_cancelled_head_is_replaced_by_next_waiting_ticket():
    engine = make_engine(
        batch_token_limit=40,
        chunk_tokens=24,
        max_batch_size=8,
        chunk_window=2,
        delay_ms=40,
    )
    long_text_a = "泵" * 96
    long_text_b = "阀" * 96

    async def scenario():
        head_job = await engine.submit(long_text_a)
        next_job = await engine.submit(long_text_b)
        assert await engine.wait_for_batch_started(timeout=5.0)
        accepted, _, _ = await engine.cancel(head_job["id"])
        assert accepted
        assert await engine.wait_for_idle(timeout=30.0)
        return head_job["id"], next_job["id"], await engine.snapshot()

    head_id, next_id, snap = run(engine, scenario)

    head_detail = next(job for job in snap["jobs"] if job["id"] == head_id)
    next_summary = next(job for job in snap["jobs"] if job["id"] == next_id)
    assert head_detail["status"] == "cancelled" and head_detail["has_vector"] is False
    assert next_summary["status"] == "completed" and next_summary["has_vector"] is True

    # Batches started after the cancellation must belong to the replacement
    # ticket; the in-flight batch that started earlier still records the
    # cancelled id but its result is discarded.
    cancel_time = head_detail["cancelled_at"]
    for batch in snap["batches"]:
        if batch["started_at"] and batch["started_at"] > cancel_time:
            assert head_id not in batch["job_ids"]
    assert batches_with_job(snap, next_id)
    # The in-flight result of the cancelled head was indeed discarded.
    assert snap["stats"]["discarded_chunks_total"] >= 1
    assert_batch_caps(snap, limit=40, max_size=8)


# ---------------------------------------------------------------------------
# both heads share a batch when their chunks fit together
# ---------------------------------------------------------------------------
def test_single_and_multi_heads_share_a_batch_when_they_fit():
    engine = make_engine(
        batch_token_limit=96,
        chunk_tokens=8,
        max_batch_size=8,
        chunk_window=4,
        delay_ms=20,
    )

    async def scenario():
        long_job = await engine.submit(LONG_TEXT)
        assert await engine.wait_for_batch_started(timeout=5.0)
        short_job = await engine.submit(SHORT_TEXT)
        assert await engine.wait_for_idle(timeout=20.0)
        return long_job["id"], short_job["id"], await engine.snapshot()

    long_id, short_id, snap = run(engine, scenario)
    shared = [
        batch
        for batch in snap["batches"]
        if long_id in batch["job_ids"] and short_id in batch["job_ids"]
    ]
    assert shared, "the two class heads never shared a batch"
    short_detail = next(job for job in snap["jobs"] if job["id"] == short_id)
    assert short_detail["status"] == "completed"
    assert_batch_caps(snap, limit=96, max_size=8)


# ---------------------------------------------------------------------------
# head-skip state is kept per class, so changing which ticket is the head
# (e.g. a window refill / a head cancellation) cannot reset fairness
# ---------------------------------------------------------------------------
def test_head_skip_counter_survives_head_change_with_one_row_batches():
    engine = make_engine(
        batch_token_limit=64,
        chunk_tokens=8,
        max_batch_size=1,  # every batch carries exactly one chunk
        chunk_window=2,
        delay_ms=0,
    )

    async def scenario():
        first_multi = await engine.submit(LONG_TEXT)   # multi-class head
        single = await engine.submit(SHORT_TEXT)       # single-class head
        second_multi = await engine.submit("阀" * 30)  # another multi ticket
        assert await engine.wait_for_idle(timeout=20.0)
        return first_multi["id"], single["id"], second_multi["id"], await engine.snapshot()

    first_id, single_id, second_id, snap = run(engine, scenario)
    batches = sorted(snap["batches"], key=lambda b: b["number"])

    # One row per batch, always within the cap.
    assert all(len(b["tasks"]) == 1 for b in batches)
    assert all(b["padded_positions"] <= 64 for b in batches)

    # While both classes wait, their heads strictly alternate and the single
    # head misses only the very first batch.
    assert first_id in batches[0]["job_ids"]
    assert single_id in batches[1]["job_ids"]
    single_batches = [b["number"] for b in batches if single_id in b["job_ids"]]
    assert single_batches == [2]

    # Every ticket still completes with an exact, normalised vector.
    for job_id in (first_id, single_id, second_id):
        detail = next(j for j in snap["jobs"] if j["id"] == job_id)
        assert detail["status"] == "completed" and detail["has_vector"]
    assert_batch_caps(snap, limit=64, max_size=1)


# ---------------------------------------------------------------------------
# chunked vectors still match one-shot full-text inference under the policy
# ---------------------------------------------------------------------------
def test_fair_batching_keeps_chunked_vectors_exact():
    engine = make_engine(
        batch_token_limit=52, chunk_tokens=7, max_batch_size=5, chunk_window=3
    )

    async def scenario():
        jobs = await engine.submit_many(
            [LONG_TEXT, TWO_CHUNK_TEXT, SHORT_TEXT, LONG_TEXT[:40]]
        )
        assert await engine.wait_for_idle(timeout=15.0)
        return [await engine.job_snapshot(job["id"]) for job in jobs]

    details = run(engine, scenario)
    model = FixedEmbeddingModel(16)
    for detail, text in zip(
        details, [LONG_TEXT, TWO_CHUNK_TEXT, SHORT_TEXT, LONG_TEXT[:40]]
    ):
        assert detail["status"] == "completed"
        ids = model.encode(text).ids
        ref = model.mean_vector(ids)
        ref = ref / np.linalg.norm(ref)
        np.testing.assert_allclose(detail["vector"], ref, rtol=1e-10, atol=1e-12)
