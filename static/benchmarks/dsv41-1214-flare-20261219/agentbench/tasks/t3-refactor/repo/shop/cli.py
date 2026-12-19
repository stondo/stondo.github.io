import argparse
import json
import sys

from shop import calc_total


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shop-total")
    ap.add_argument("items", help='JSON list like [["9.99", 2]]')
    ap.add_argument("--coupon")
    ap.add_argument("--tax")
    a = ap.parse_args(argv)
    print(calc_total(json.loads(a.items), a.coupon, a.tax))
    return 0


if __name__ == "__main__":
    sys.exit(main())
