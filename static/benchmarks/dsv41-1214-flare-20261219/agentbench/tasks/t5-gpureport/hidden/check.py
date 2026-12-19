import json, os, subprocess, sys, tempfile
here = os.getcwd()
script = os.path.join(here, "gpu-report.sh")
results = []

def run(inp, args=None, stdin=True):
    if args is None and not stdin:
        args = []
    if stdin:
        return subprocess.run(["bash", script] + (args or []), input=inp, capture_output=True, text=True, timeout=20)
    return subprocess.run(["bash", script] + args, capture_output=True, text=True, timeout=20)

def case(name, fn):
    try:
        fn(); results.append((name, True, ""))
    except Exception as e:
        results.append((name, False, repr(e)[:300]))

H = "index, name, memory.used [MiB], memory.total [MiB], power.draw [W], power.limit [W], temperature.gpu, utilization.gpu [%]\n"
R0 = "0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 90112 MiB, 97887 MiB, 301.42 W, 325.00 W, 71, 98 %\n"
R1 = "1, NVIDIA GeForce RTX 5090, 1024 MiB, 32607 MiB, [N/A], 500.00 W, 45, [Not Supported]\n"

def exp0():
    return {"index": 0, "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "mem_used_mib": 90112, "mem_total_mib": 97887,
            "power_w": 301.42, "power_limit_w": 325.0, "temp_c": 71, "util_pct": 98}

def t_exec():
    assert os.access(script, os.X_OK)

def t_file_arg():
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(H + R0)
    p = subprocess.run([script, f.name], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == [exp0()]

def t_stdin_types():
    p = run(H + R0 + R1)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out[0] == exp0()
    assert isinstance(out[0]["power_w"], float) and isinstance(out[0]["power_limit_w"], float)
    assert isinstance(out[0]["temp_c"], int) and not isinstance(out[0]["temp_c"], bool)
    assert out[1] == {"index": 1, "name": "NVIDIA GeForce RTX 5090", "mem_used_mib": 1024, "mem_total_mib": 32607, "power_w": None,
                      "power_limit_w": 500.0, "temp_c": 45, "util_pct": None}

def t_integer_power_is_float():
    p = run(H + "0, X, 1 MiB, 2 MiB, 300 W, 325 W, 50, 0 %\n")
    out = json.loads(p.stdout)[0]
    assert out["power_w"] == 300.0 and isinstance(out["power_w"], float)

def t_reordered():
    h = "name, index, utilization.gpu [%], temperature.gpu, power.limit [W], power.draw [W], memory.total [MiB], memory.used [MiB]\n"
    r = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 0, 98 %, 71, 325.00 W, 301.42 W, 97887 MiB, 90112 MiB\n"
    p = run(h + r)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == [exp0()]

def t_missing_field():
    h = "index, name, memory.used [MiB], memory.total [MiB], power.draw [W], power.limit [W], temperature.gpu\n"
    p = run(h + "0, X, 1 MiB, 2 MiB, 3 W, 4 W, 5\n")
    assert p.returncode == 2 and p.stderr.strip() and not p.stdout.strip()

def t_empty_rows():
    p = run(H)
    assert p.returncode == 0 and json.loads(p.stdout) == []

def t_plain_na_and_quotes_in_name():
    p = run(H + '0, GPU "Lab" #2, N/A, 97887 MiB, 10.5 W, 325.00 W, N/A, 3 %\n')
    out = json.loads(p.stdout)[0]
    assert out["name"] == 'GPU "Lab" #2' and out["mem_used_mib"] is None and out["temp_c"] is None and out["util_pct"] == 3

def t_crlf_and_trailing_blank():
    p = run((H + R0).replace("\n", "\r\n") + "\r\n")
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == [exp0()]

def t_fixture():
    p = run(None, ["fixtures/two-gpus.csv"], stdin=False)
    assert p.returncode == 0 and len(json.loads(p.stdout)) == 2

for n, f in list(globals().items()):
    if n.startswith("t_"):
        case(n, f)
ok = sum(1 for _, s, _ in results if s)
for n, s, e in results:
    print(("PASS " if s else "FAIL ") + n + ("" if s else " " + e))
print(f"{ok} passed, {len(results) - ok} failed")
sys.exit(0 if ok == len(results) else 1)
