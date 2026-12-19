Refactor request for the `shop` package in this repository.

`calc_total(items, coupon=None, tax=None)` is used all over the code base and its positional arguments keep causing bugs. Do this:

1. Rename it to `order_total(items, *, coupon=None, tax_rate=None)`. `coupon` and `tax_rate` become keyword-only. `tax_rate` replaces `tax` and means the same thing.
2. Keep `calc_total` importable from `shop.pricing` as a deprecated wrapper. It must accept the old call styles (positional and `tax=`), emit a `DeprecationWarning` that names `order_total`, and return the same result as before.
3. Update every caller inside the package (including the CLI) to use `order_total`. After the change, no module in `shop/` except the wrapper itself may call `calc_total`.
4. Behavior must not change. Existing tests must still pass. Do not edit the existing tests, add new ones instead.

Run `python3 -m pytest -q` before you finish.
