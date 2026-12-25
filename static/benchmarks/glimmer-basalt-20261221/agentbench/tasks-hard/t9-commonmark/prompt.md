Implement a CommonMark 0.31.2 parser and HTML renderer in `cmark.py`: `to_html(markdown: str) -> str` must return the HTML that the reference implementation produces.

- `SPEC.md` is the full specification, with all of its examples.
- `tests/examples.json` holds a third of the spec's examples, and `tests/test_examples.py` runs them (`python3 -m pytest -q`). The comparison normalizes insignificant whitespace in the HTML, as the official test runner does.
- Your work is scored on ALL 652 examples of the spec, not only the visible ones. Every example counts the same. Partial results count, so a parser that passes most examples is far better than an unfinished one.
- Python standard library only. Do not install or import any Markdown or CommonMark package, and do not copy code from one. Do not hard-code example outputs. The scorer runs your module in an interpreter without site-packages.
- Each example must finish within 2 seconds.
- You have about 40 minutes of wall time. Get the block structure (paragraphs, headings, code blocks, block quotes, lists, HTML blocks, link reference definitions) and the inline structure (code spans, emphasis with the delimiter algorithm, links and images, autolinks, raw HTML, escapes, entities, line breaks) working early, then improve the failures. Keep `cmark.py` importable at all times.

When you are done, reply with the number of visible examples that pass.
