`fetcher.py` downloads many URLs concurrently for our crawler. Users report three problems:

1. We asked for at most 4 requests in flight and the upstream rate limiter banned us for running 50 at once.
2. `fetch_all` returns results in a random order, but callers zip them with the input URLs.
3. When one URL fails, the whole call blows up and we lose every other result. Instead, a failed URL must produce a `FetchError` object in its slot (with the URL and the original exception), after `retries` extra attempts. Successful results stay as they are.

Also, `timeout` is per attempt, in seconds. A request that takes longer counts as a failed attempt.

Fix `fetcher.py`. Keep the signature of `fetch_all(urls, fetch, *, limit=4, retries=0, timeout=None)`, where `fetch` is an async function taking one URL. Add tests. Run `python3 -m pytest -q` before you finish. Only the standard library and pytest are available (no pytest-asyncio), so use `asyncio.run` in tests.
