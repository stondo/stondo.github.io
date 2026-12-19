Our job scheduler needs `next_run(expr, after)` in `cronnext.py`. There is a stub. Do not add dependencies (no croniter, standard library only).

- `expr` is a standard 5-field cron expression: minute, hour, day of month, month, day of week.
- `after` is a naive `datetime`. Return the first matching naive `datetime` strictly after `after`, with seconds and microseconds set to 0.
- Support `*`, numbers, ranges `a-b`, steps `*/n` and `a-b/n` and `a/n` (meaning from a to the end of the field range), comma lists of any of these, month names `jan`..`dec` and day names `sun`..`sat` (case-insensitive, usable in ranges like `mon-fri`).
- Day of week: 0 and 7 both mean Sunday.
- Follow classic Vixie cron for days: if both the day-of-month and the day-of-week fields are restricted (neither starts with `*`), a day matches when EITHER field matches. If one of them starts with `*`, only the other one is used.
- Raise `ValueError` for invalid expressions (wrong field count, out-of-range values, a step of 0, a reversed range like `5-1`, unknown names).
- If no time can match within the next 5 years (for example `0 0 31 2 *`), raise `ValueError` instead of looping forever.
- It must be fast: 1000 calls must take well under a second for typical expressions, so do not step minute by minute through years.

Add tests. Run `python3 -m pytest -q` before you finish.
