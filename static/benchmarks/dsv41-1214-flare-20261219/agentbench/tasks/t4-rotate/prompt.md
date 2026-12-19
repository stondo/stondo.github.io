Our log rotation script `rotate.py` misbehaved on a production box last night. The ops log is in `incident.log` in this repository. Find the root causes and fix `rotate.py`.

What it must do, per `rotate(directory, base, keep)`:
- `base.log` is the live file. Rotated files are `base.log.1`, `base.log.2`, ... where 1 is the newest. A rotated file can also be gzipped as `base.log.N.gz` and counts the same as `base.log.N`.
- `rotate` shifts every rotated file up by one (N becomes N+1, keeping its `.gz` suffix if it has one), moves `base.log` to `base.log.1`, and creates a new empty `base.log`.
- After rotating, only the newest `keep` rotated files may remain. Delete the older ones.
- Files of other bases in the same directory (for example `base-audit.log.3`) must never be touched.
- Return the list of deleted file names, sorted from newest to oldest.

Add tests that reproduce what happened in the incident. Run `python3 -m pytest -q` before you finish.
