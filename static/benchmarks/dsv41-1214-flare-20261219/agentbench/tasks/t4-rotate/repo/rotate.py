import os
import re


def _rotated(directory, base):
    pat = re.compile(re.escape(base) + r"\.log\.(\d+)")
    out = []
    for name in os.listdir(directory):
        m = pat.match(name)
        if m:
            out.append(name)
    return sorted(out)


def rotate(directory, base, keep):
    files = _rotated(directory, base)
    for name in reversed(files):
        n = int(name.split(".")[2])
        new = name.replace(f".log.{n}", f".log.{n + 1}")
        os.rename(os.path.join(directory, name), os.path.join(directory, new))
    live = os.path.join(directory, f"{base}.log")
    os.rename(live, os.path.join(directory, f"{base}.log.1"))
    open(live, "w").close()
    deleted = []
    for name in _rotated(directory, base)[keep:]:
        os.remove(os.path.join(directory, name))
        deleted.append(name)
    return deleted
