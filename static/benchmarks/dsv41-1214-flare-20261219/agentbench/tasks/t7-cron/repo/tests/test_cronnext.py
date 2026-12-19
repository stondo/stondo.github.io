from datetime import datetime
from cronnext import next_run


def test_every_minute():
    assert next_run("* * * * *", datetime(2026, 1, 1, 10, 0, 30)) == datetime(2026, 1, 1, 10, 1)
