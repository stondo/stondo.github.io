"""Next fire time for 5-field cron expressions."""
from datetime import datetime


def next_run(expr: str, after: datetime) -> datetime:
    raise NotImplementedError
