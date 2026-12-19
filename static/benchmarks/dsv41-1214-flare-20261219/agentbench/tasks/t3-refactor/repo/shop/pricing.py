from decimal import Decimal, ROUND_HALF_UP

COUPONS = {"WELCOME10": ("percent", Decimal("10")), "FIVEOFF": ("fixed", Decimal("5.00"))}


def _q(x):
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def calc_total(items, coupon=None, tax=None):
    """items: iterable of (unit_price: str|Decimal, qty: int). tax: percent as str/Decimal."""
    subtotal = sum((Decimal(str(p)) * q for p, q in items), Decimal("0"))
    if coupon:
        kind, value = COUPONS[coupon]
        if kind == "percent":
            subtotal -= subtotal * value / 100
        else:
            subtotal = max(Decimal("0"), subtotal - value)
    if tax is not None:
        subtotal += subtotal * Decimal(str(tax)) / 100
    return _q(subtotal)
