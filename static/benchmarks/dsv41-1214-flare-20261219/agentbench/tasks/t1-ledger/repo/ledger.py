"""Monthly balances from a bank CSV export."""
import csv
from datetime import datetime


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def signed_amount(row):
    amount = float(row["amount"])
    kind = row["type"]
    if kind == "debit":
        return -amount
    if kind == "refund":
        return -amount if amount > 0 else amount
    return amount


def month_key(ts):
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone()
    return f"{dt.year:04d}-{dt.month:02d}"


def balance_by_month(rows):
    out = {}
    for row in rows:
        key = month_key(row["timestamp"])
        out[key] = out.get(key, 0) + signed_amount(row)
    return dict(sorted(out.items()))


def running_balance(rows, opening=0):
    total = opening
    series = []
    for key, delta in balance_by_month(rows).items():
        total += delta
        series.append((key, total))
    return series
