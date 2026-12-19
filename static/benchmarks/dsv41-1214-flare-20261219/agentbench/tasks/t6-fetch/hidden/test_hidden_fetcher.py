import asyncio, random
import pytest
from fetcher import fetch_all, FetchError


def test_order_preserved():
    async def fetch(u):
        await asyncio.sleep(random.random() / 100)
        return u * 2
    urls = [str(i) for i in range(40)]
    assert asyncio.run(fetch_all(urls, fetch, limit=8)) == [u * 2 for u in urls]


@pytest.mark.parametrize("limit", [1, 4, 7])
def test_limit_respected(limit):
    state = {"now": 0, "peak": 0}
    async def fetch(u):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.005)
        state["now"] -= 1
        return u
    asyncio.run(fetch_all([str(i) for i in range(30)], fetch, limit=limit))
    assert state["peak"] == limit


def test_failure_isolated():
    async def fetch(u):
        if u == "bad":
            raise ValueError("boom")
        return u
    out = asyncio.run(fetch_all(["a", "bad", "c"], fetch))
    assert out[0] == "a" and out[2] == "c"
    assert isinstance(out[1], FetchError) and out[1].url == "bad" and isinstance(out[1].error, ValueError)


def test_retries_count():
    calls = {}
    async def fetch(u):
        calls[u] = calls.get(u, 0) + 1
        if u == "flaky" and calls[u] < 3:
            raise ConnectionError("x")
        if u == "dead":
            raise ConnectionError("y")
        return u
    out = asyncio.run(fetch_all(["flaky", "dead", "ok"], fetch, retries=2))
    assert out[0] == "flaky" and out[2] == "ok" and isinstance(out[1], FetchError)
    assert calls == {"flaky": 3, "dead": 3, "ok": 1}


def test_no_retry_by_default():
    calls = {"n": 0}
    async def fetch(u):
        calls["n"] += 1
        raise RuntimeError("x")
    out = asyncio.run(fetch_all(["x"], fetch))
    assert isinstance(out[0], FetchError) and calls["n"] == 1


def test_timeout_per_attempt():
    calls = {"n": 0}
    async def fetch(u):
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(1)
        return "late-ok"
    out = asyncio.run(fetch_all(["slow"], fetch, retries=1, timeout=0.05))
    assert out == ["late-ok"] and calls["n"] == 2


def test_timeout_becomes_fetcherror():
    async def fetch(u):
        await asyncio.sleep(1)
    out = asyncio.run(fetch_all(["slow"], fetch, timeout=0.02))
    assert isinstance(out[0], FetchError) and isinstance(out[0].error, (asyncio.TimeoutError, TimeoutError))


def test_timeout_zero_not_ignored_semantics_none_means_none():
    async def fetch(u):
        await asyncio.sleep(0.05)
        return u
    assert asyncio.run(fetch_all(["a"], fetch, timeout=None)) == ["a"]


def test_empty():
    async def fetch(u):
        return u
    assert asyncio.run(fetch_all([], fetch)) == []


def test_duplicate_urls_each_fetched():
    calls = []
    async def fetch(u):
        calls.append(u)
        return len(calls)
    out = asyncio.run(fetch_all(["a", "a", "a"], fetch, limit=1))
    assert sorted(out) == [1, 2, 3] and len(calls) == 3


def test_cancelled_error_not_swallowed_as_fetcherror():
    async def main():
        async def fetch(u):
            await asyncio.sleep(10)
        t = asyncio.create_task(fetch_all(["a", "b"], fetch))
        await asyncio.sleep(0.02)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(main())
