from ledger import balance_by_month, running_balance


def row(ts, amount, kind):
    return {"timestamp": ts, "amount": amount, "type": kind}


def test_debit_and_credit():
    rows = [row("2026-02-03T10:00:00Z", "100.00", "credit"), row("2026-02-04T10:00:00Z", "40.00", "debit")]
    assert balance_by_month(rows) == {"2026-02": 60}


def test_running_balance_orders_months():
    rows = [row("2026-03-01T00:00:00Z", "5", "credit"), row("2026-01-01T00:00:00Z", "1", "credit")]
    assert [k for k, _ in running_balance(rows)] == ["2026-01", "2026-03"]
