from . import pricing


def invoice_lines(cart):
    lines = [f"{q} x {p}" for p, q in cart.lines]
    lines.append(f"TOTAL {pricing.calc_total(cart.lines, coupon=cart.coupon, tax=cart.tax_rate)}")
    return lines


def preview_without_coupon(cart):
    return pricing.calc_total(cart.lines, None, cart.tax_rate)
