from decimal import Decimal
import warnings
from shop.cart import Cart
from shop.invoice import invoice_lines
from shop.reports import daily_revenue


def test_cart_total():
    c = Cart(tax_rate="22")
    c.add("10.00", 2)
    c.coupon = "WELCOME10"
    assert c.total() == Decimal("21.96")


def test_invoice():
    c = Cart()
    c.add("3.10", 1)
    c.coupon = "FIVEOFF"
    assert invoice_lines(c)[-1] == "TOTAL 0.00"


def test_reports():
    assert daily_revenue([{"items": [("1.005", 1)]}, {"items": [("2", 3)], "tax": 10}]) == Decimal("7.61")
