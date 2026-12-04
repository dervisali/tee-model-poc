"""Tests for embedding batching controls."""

import time

import pytest

from src import embeddings


def test_embed_passages_uses_configured_batch_size_and_sleep(monkeypatch):
    calls: list[list[str]] = []
    sleeps: list[float] = []

    monkeypatch.setattr(embeddings.settings, "EMBED_BATCH_SIZE", 2)
    monkeypatch.setattr(embeddings.settings, "EMBED_SLEEP_BETWEEN_BATCHES", 0.25)
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))

    def fake_embed(texts, *, task_type):
        calls.append(list(texts))
        assert task_type == "RETRIEVAL_DOCUMENT"
        return [[float(len(text))] for text in texts]

    monkeypatch.setattr(embeddings, "_embed", fake_embed)

    out = embeddings.embed_passages(["a", "bb", "ccc", "dddd", "eeeee"])

    assert calls == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert sleeps == [pytest.approx(0.25, abs=0.01)] * 2
    assert out == [[1.0], [2.0], [3.0], [4.0], [5.0]]


def test_embed_passages_counts_api_latency_toward_the_pacing_interval(monkeypatch):
    """A slow API call must not be followed by another full sleep."""
    sleeps: list[float] = []

    monkeypatch.setattr(embeddings.settings, "EMBED_BATCH_SIZE", 1)
    monkeypatch.setattr(embeddings.settings, "EMBED_SLEEP_BETWEEN_BATCHES", 0.2)
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))

    clock = {"t": 0.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

    def slow_embed(texts, *, task_type):
        clock["t"] += 0.5  # call takes longer than the pacing interval
        return [[1.0] for _ in texts]

    monkeypatch.setattr(embeddings, "_embed", slow_embed)

    embeddings.embed_passages(["a", "b", "c"])

    assert sleeps == []  # 0.5s call already exceeds the 0.2s interval


def test_embed_passages_wall_time_improves_with_simulated_latency(monkeypatch):
    """Simulated 40 ms API + 80 ms pacing: old (latency+sleep) vs new (max)."""
    monkeypatch.setattr(embeddings.settings, "EMBED_BATCH_SIZE", 1)
    monkeypatch.setattr(embeddings.settings, "EMBED_SLEEP_BETWEEN_BATCHES", 0.08)

    def fake_embed(texts, *, task_type):
        time.sleep(0.04)
        return [[1.0] for _ in texts]

    monkeypatch.setattr(embeddings, "_embed", fake_embed)

    started = time.perf_counter()
    embeddings.embed_passages(["a"] * 6)
    elapsed = time.perf_counter() - started

    old_estimate = 6 * 0.04 + 5 * 0.08  # call + fixed sleep after each batch
    assert elapsed < old_estimate * 0.85
