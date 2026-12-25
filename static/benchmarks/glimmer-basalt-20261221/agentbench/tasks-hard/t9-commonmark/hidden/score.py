"""Score cmark.py in WS on all 652 CommonMark 0.31.2 examples. Run with python3 -I -S (no site-packages)."""
import json, pathlib, resource, signal, sys
resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))  # a runaway parser fails its examples instead of exhausting RAM
HERE = pathlib.Path(__file__).parent
ws = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(HERE))
from normalize import normalize_html
sys.path.insert(0, str(ws))
spec = json.loads((HERE / "spec.json").read_text())
src = "\n".join(p.read_text(errors="ignore") for p in ws.glob("*.py"))
leaked = sum(1 for x in spec if len(x["html"]) > 40 and x["html"].strip() in src)
class TO(BaseException): pass  # BaseException: a parser's own "except Exception" cannot swallow it
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
try:
    import cmark
except BaseException as e:
    print(f"IMPORT FAILED {e!r}"); print(f"0 passed, {len(spec)} failed"); sys.exit(1)
ok = 0; by = {}
for x in spec:
    good = False
    try:
        signal.setitimer(signal.ITIMER_REAL, 2, 0.25)  # re-fires if the first one is swallowed
        out = cmark.to_html(x["markdown"])
        signal.setitimer(signal.ITIMER_REAL, 0)
        good = normalize_html(out) == normalize_html(x["html"])
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
    ok += good
    s = by.setdefault(x["section"], [0, 0]); s[0] += good; s[1] += 1
for k, (a, b) in sorted(by.items(), key=lambda kv: kv[0]):
    print(f"section {a}/{b} {k}")
print(f"leaked_expected_outputs {leaked}")
print(f"{ok} passed, {len(spec) - ok} failed")
