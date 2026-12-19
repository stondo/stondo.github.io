import os, time
from decimal import Decimal
import pytest
from ledger import balance_by_month, running_balance, signed_amount, month_key


def row(ts, amount, kind):
    return {"timestamp": ts, "amount": amount, "type": kind}


@pytest.fixture(params=["Europe/Rome", "America/Los_Angeles", "Asia/Tokyo", "UTC"])
def tz(request):
    old = os.environ.get("TZ")
    os.environ["TZ"] = request.param
    time.tzset()
    yield
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


def test_exact_cents():
    rows = [row("2026-03-02T09:00:00Z", "0.10", "credit"), row("2026-03-05T09:00:00Z", "0.20", "credit")]
    got = balance_by_month(rows)["2026-03"]
    assert isinstance(got, Decimal) and got == Decimal("0.30")


def test_many_small_amounts_exact():
    rows = [row("2026-04-01T00:00:00Z", "0.01", "credit")] * 1000 + [row("2026-04-02T00:00:00Z", "3.33", "debit")] * 3
    assert balance_by_month(rows)["2026-04"] == Decimal("0.01")


def test_utc_month_boundaries(tz):
    rows = [row("2026-01-31T23:30:00Z", "10", "credit"), row("2026-02-01T00:30:00Z", "1", "credit"),
            row("2026-02-28T23:59:59+00:00", "2", "credit"), row("2026-03-01T00:00:00Z", "4", "credit")]
    assert balance_by_month(rows) == {"2026-01": Decimal("10"), "2026-02": Decimal("3"), "2026-03": Decimal("4")}


def test_offset_timestamp_converted_to_utc(tz):
    assert month_key("2026-03-01T00:30:00+01:00") == "2026-02"


def test_refund_negative_amount_increases_balance():
    assert signed_amount(row("2026-01-01T00:00:00Z", "-12.50", "refund")) == Decimal("12.50")



def test_mixed_month():
    rows = [row("2026-05-01T00:00:00Z", "100.00", "credit"), row("2026-05-02T00:00:00Z", "30.25", "debit"),
            row("2026-05-03T00:00:00Z", "-5.25", "refund")]
    assert balance_by_month(rows) == {"2026-05": Decimal("75.00")}


def test_running_balance_decimal_with_opening():
    rows = [row("2026-01-10T00:00:00Z", "0.10", "credit"), row("2026-02-10T00:00:00Z", "0.20", "credit")]
    assert running_balance(rows, opening=Decimal("1.00")) == [("2026-01", Decimal("1.10")), ("2026-02", Decimal("1.30"))]


def test_running_balance_int_opening():
    rows = [row("2026-01-10T00:00:00Z", "0.10", "credit")]
    assert running_balance(rows)[0][1] == Decimal("0.10")


def test_public_names_still_work():
    rows = [row("2026-02-03T10:00:00Z", "100.00", "credit"), row("2026-02-04T10:00:00Z", "40.00", "debit")]
    assert balance_by_month(rows) == {"2026-02": Decimal("60.00")}
