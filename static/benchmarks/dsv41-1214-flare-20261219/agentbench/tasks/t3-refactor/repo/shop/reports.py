from shop.pricing import calc_total as total_of


def daily_revenue(orders):
    """orders: list of dicts with items, coupon and tax."""
    return sum((total_of(o["items"], o.get("coupon"), o.get("tax")) for o in orders), start=0)
