Implement `apply_patch(doc, patch)` in `jpatch.py` following RFC 6902 (JSON Patch) and RFC 6901 (JSON Pointer). Standard library only.

- `doc` is a parsed JSON value (dict, list, str, int, float, bool, None). `patch` is a list of operation dicts.
- Support all six operations: `add`, `remove`, `replace`, `move`, `copy`, `test`.
- Return the new document. Never mutate the input `doc`, also not when the patch fails halfway.
- If any operation fails (missing path, bad index, failed `test`, missing member like `value` or `from`, unknown op, moving a location into one of its own children), raise `PatchError` (already defined) and apply nothing.
- Follow the RFCs exactly, including the details: `~1` and `~0` escaping, the `-` array index, the empty path "" meaning the whole document, array index rules (no leading zeros, `add` may use index == length), and `test` comparing JSON values (so `1` equals `1.0` but `true` does not equal `1`, and object key order does not matter).

Add tests. Run `python3 -m pytest -q` before you finish.
