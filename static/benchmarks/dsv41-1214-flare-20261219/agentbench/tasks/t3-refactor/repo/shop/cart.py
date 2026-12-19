from .pricing import calc_total


class Cart:
    def __init__(self, tax_rate=None):
        self.lines = []
        self.coupon = None
        self.tax_rate = tax_rate

    def add(self, price, qty=1):
        self.lines.append((price, qty))

    def total(self):
        return calc_total(self.lines, self.coupon, self.tax_rate)
