Write `gpu-report.sh` in this repository. Our monitoring agent will call it on hosts that only have bash, coreutils, awk and python3 (standard library only, no jq).

Input: the output of
`nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.draw,power.limit,temperature.gpu,utilization.gpu --format=csv`
either from the file given as the first argument, or from stdin when there is no argument. `fixtures/two-gpus.csv` is a real sample.

Output on stdout: one JSON array, one object per GPU, in input order, with exactly these keys:
`index` (int), `name` (string), `mem_used_mib` (int), `mem_total_mib` (int), `power_w` (float), `power_limit_w` (float), `temp_c` (int), `util_pct` (int).
- Strip units (`MiB`, `W`, `%`) and surrounding spaces.
- A value of `[N/A]`, `N/A` or `[Not Supported]` becomes JSON `null`.
- Exit with status 2 and a message on stderr if the header does not contain all eight fields. The fields can come in any order. Use the header to map them.
- Exit with status 0 and print `[]` if there are no GPU rows.

Make the script executable. Check it on the fixture before you finish.
