import asyncio
from fetcher import fetch_all


def test_basic():
    async def fetch(u):
        return u.upper()
    assert asyncio.run(fetch_all(["a"], fetch)) == ["A"]
