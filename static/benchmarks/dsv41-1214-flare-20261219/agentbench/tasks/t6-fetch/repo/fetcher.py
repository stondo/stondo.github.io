import asyncio
from dataclasses import dataclass


@dataclass
class FetchError:
    url: str
    error: BaseException


async def _one(url, fetch, limit, retries, timeout):
    sem = asyncio.Semaphore(limit)
    async with sem:
        for attempt in range(retries + 1):
            try:
                if timeout:
                    return await asyncio.wait_for(fetch(url), timeout)
                return await fetch(url)
            except Exception:
                if attempt == retries:
                    raise


async def fetch_all(urls, fetch, *, limit=4, retries=0, timeout=None):
    tasks = [asyncio.create_task(_one(u, fetch, limit, retries, timeout)) for u in urls]
    results = []
    for fut in asyncio.as_completed(tasks):
        results.append(await fut)
    return results
