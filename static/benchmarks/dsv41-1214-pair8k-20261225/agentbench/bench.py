#!/usr/bin/env python3
"""Run the agent tasks through OpenCode (headless) against one model lane and score them with hidden tests.

usage: bench.py LANE RUNS [PARALLEL] [TASK ...]
LANE is a key of LANES below. Results go to results/<LANE>/.
"""
import json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLARE = os.environ.get("FLARE_URL", "http://127.0.0.1:8000/v1")
BASALT = os.environ.get("BASALT_URL", "http://127.0.0.1:8000/v1")
LANES = {
    "ernie55": (FLARE, "ERNIE-5.5-Flash-Preview"),
    "dsv41-v4": (FLARE, "DeepSeek-V4.1-Flash"),
    "dsv41-v7": (FLARE, "DeepSeek-V4.1-Flash"),
    "dsv41-p8": (FLARE, "DeepSeek-V4.1-Flash"),
    "dsv41-p8dcp": (FLARE, "DeepSeek-V4.1-Flash"),
    "qwen4": (BASALT, "qwen4-35b-a3b"),
    "glimmer": (BASALT, "Muse Glimmer 1.5 30B NVFP4"),
}
EFFORT = os.environ.get("EFFORT", "high")
TIMEOUT = int(os.environ.get("TASK_TIMEOUT", "1800"))
WORK = Path(os.environ.get("WORK", "/tmp/agentbench"))
TASKS = HERE / os.environ.get("TASKS_DIR", "tasks")


def make_config(lane):
    url, model = LANES[lane]
    cfg_home = WORK / lane / "xdg-config"
    (cfg_home / "opencode").mkdir(parents=True, exist_ok=True)
    ref = f"lane/{model}"
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "model": ref,
        "small_model": ref,
        "permission": {"bash": "allow", "edit": "allow", "write": "allow", "external_directory": "deny"},
        "agent": {"general": {"model": ref}, "explore": {"model": ref}},
        "provider": {"lane": {"npm": "@ai-sdk/openai-compatible", "name": lane,
                              "options": {"apiKey": "local", "baseURL": url, "timeout": 900000},
                              "models": {model: {"name": model, "limit": {"context": 262144, "output": 32768},
                                                 "options": {"reasoningEffort": EFFORT}}}}},
    }
    (cfg_home / "opencode" / "opencode.json").write_text(json.dumps(cfg, indent=1))
    return cfg_home, ref


def score(task, ws):
    hidden = TASKS / task / "hidden"
    env = dict(os.environ, PATH=f"{HERE}/.venv/bin:{os.environ['PATH']}")
    if (hidden / "score.py").exists():
        try:
            p = subprocess.run(["python3", "-I", "-S", str(hidden / "score.py"), str(ws)], capture_output=True, text=True, timeout=3600)
        except subprocess.TimeoutExpired:
            return (0, 1), "SCORER TIMEOUT after 3600s"
        m = re.search(r"(\d+) passed, (\d+) failed", p.stdout)
        return (int(m[1]), int(m[1]) + int(m[2])) if m else (0, 1), (p.stdout + p.stderr)[-6000:]
    if task == "t2-ratelimit":
        shutil.copy(hidden / "hidden.rs", ws / "tests" / "zz_hidden.rs")
        p = subprocess.run(["cargo", "test", "--test", "zz_hidden"], cwd=ws, capture_output=True, text=True, env=env, timeout=600)
        m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", p.stdout)
        return (int(m[1]), int(m[1]) + int(m[2])) if m else (0, 10), (p.stdout + p.stderr)[-3000:]
    if task == "t5-gpureport":
        p = subprocess.run(["python3", str(hidden / "check.py")], cwd=ws, capture_output=True, text=True, env=env, timeout=300)
        m = re.search(r"(\d+) passed, (\d+) failed", p.stdout)
        return (int(m[1]), int(m[1]) + int(m[2])) if m else (0, 10), (p.stdout + p.stderr)[-3000:]
    f = next(hidden.glob("*.py"))
    shutil.copy(f, ws / "tests" / f.name)
    p = subprocess.run(["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{f.name}"], cwd=ws,
                       capture_output=True, text=True, env=env, timeout=600)
    passed = int((re.search(r"(\d+) passed", p.stdout) or [0, 0])[1])
    failed = int((re.search(r"(\d+) failed", p.stdout) or [0, 0])[1]) + int((re.search(r"(\d+) error", p.stdout) or [0, 0])[1])
    if passed + failed == 0:
        failed = len(re.findall(r"^def test_", f.read_text(), re.M))
    return (passed, passed + failed), (p.stdout + p.stderr)[-3000:]


def run_one(lane, task, k):
    cfg_home, ref = make_config(lane)
    d = WORK / lane / f"{task}-r{k}"
    shutil.rmtree(d, ignore_errors=True)
    ws = d / "ws"
    shutil.copytree(TASKS / task / "repo", ws)
    subprocess.run("git init -q && git add -A && git -c user.name=bench -c user.email=bench@local commit -qm init", shell=True, cwd=ws, check=True)
    prompt = (TASKS / task / "prompt.md").read_text()
    env = dict(os.environ, XDG_CONFIG_HOME=str(cfg_home), PATH=f"{HERE}/.venv/bin:{os.environ['PATH']}")
    t0 = time.time()
    with open(d / "events.jsonl", "w") as out, open(d / "stderr.log", "w") as err:
        try:
            p = subprocess.run(["opencode", "run", "--standalone", "--auto", "--archived", "--format", "json", "-m", ref,
                                "--title", f"agentbench {lane} {task} r{k}", prompt],
                               cwd=ws, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, timeout=TIMEOUT)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    wall = time.time() - t0
    diff = subprocess.run(["git", "diff", "--stat", "HEAD"], cwd=ws, capture_output=True, text=True).stdout
    tests_touched = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "tests", "fixtures"], cwd=ws, capture_output=True, text=True).stdout.split()
    stats = parse_events(d / "events.jsonl")
    (passed, total), log = score(task, ws)
    (d / "score.log").write_text(log)
    rec = {"lane": lane, "task": task, "run": k, "rc": rc, "wall_s": round(wall, 1), "passed": passed, "total": total,
           "existing_tests_modified": [t for t in tests_touched if not t.startswith("tests/test_new")], "diffstat": diff.strip().splitlines()[-1:] , **stats}
    (d / "result.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)
    return rec


def parse_events(path):
    tools, tokens, steps, errors = 0, {"input": 0, "output": 0, "reasoning": 0}, 0, []
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        typ = e.get("type")
        part = e.get("part") or {}
        if typ == "tool_use" or part.get("type") == "tool":
            tools += 1
        if typ == "step_finish" or part.get("type") == "step-finish":
            steps += 1
            t = part.get("tokens") or {}
            for k in tokens:
                tokens[k] += int(t.get(k) or 0)
        if typ == "error":
            errors.append(str(e)[:300])
    return {"tool_calls": tools, "steps": steps, "tokens": tokens, "errors": errors[:3]}


def main():
    lane, runs = sys.argv[1], int(sys.argv[2])
    par = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    tasks = sys.argv[4:] or sorted(p.name for p in TASKS.iterdir())
    jobs = [(lane, t, k) for k in range(1, runs + 1) for t in tasks]
    with ThreadPoolExecutor(par) as ex:
        recs = list(ex.map(lambda j: run_one(*j), jobs))
    outdir = HERE / "results" / (lane + os.environ.get("RESULT_SUFFIX", ""))
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (outdir / f"{stamp}.json").write_text(json.dumps(recs, indent=1))
    tp = sum(r["passed"] for r in recs); tt = sum(r["total"] for r in recs)
    full = sum(r["passed"] == r["total"] for r in recs)
    print(f"{lane}: {tp}/{tt} hidden tests, {full}/{len(recs)} runs fully solved, wall median "
          f"{sorted(r['wall_s'] for r in recs)[len(recs)//2]}s")


if __name__ == "__main__":
    main()
