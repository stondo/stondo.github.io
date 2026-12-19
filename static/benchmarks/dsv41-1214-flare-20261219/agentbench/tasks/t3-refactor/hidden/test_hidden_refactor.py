import ast, pathlib, warnings
from decimal import Decimal
import pytest
import shop
from shop import pricing
from shop.cart import Cart
from shop.invoice import invoice_lines, preview_without_coupon
from shop.reports import daily_revenue
from shop.cli import main

PKG = pathlib.Path(shop.__file__).parent


def test_order_total_keyword_only():
    assert pricing.order_total([("10", 1)], coupon="WELCOME10", tax_rate="10") == Decimal("9.90")
    with pytest.raises(TypeError):
        pricing.order_total([("10", 1)], "WELCOME10")


def test_order_total_rejects_old_tax_kw():
    with pytest.raises(TypeError):
        pricing.order_total([("10", 1)], tax="10")


def test_wrapper_positional_warns():
    with pytest.warns(DeprecationWarning, match="order_total"):
        assert pricing.calc_total([("10", 1)], "WELCOME10", "10") == Decimal("9.90")


def test_wrapper_tax_kw_warns():
    with pytest.warns(DeprecationWarning, match="order_total"):
        assert pricing.calc_total([("10", 1)], tax="22") == Decimal("12.20")


def test_package_level_import_still_works():
    from shop import calc_total  # noqa
    with pytest.warns(DeprecationWarning):
        calc_total([("1", 1)])


def test_callers_do_not_warn():
    c = Cart(tax_rate="22")
    c.add("10.00", 2)
    c.coupon = "WELCOME10"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert c.total() == Decimal("21.96")
        assert invoice_lines(c)[-1] == "TOTAL 21.96"
        assert preview_without_coupon(c) == Decimal("24.40")
        assert daily_revenue([{"items": [("1.005", 1)]}, {"items": [("2", 3)], "tax": 10}]) == Decimal("7.61")
        assert main(['[["9.99", 2]]', "--coupon", "FIVEOFF", "--tax", "10"]) == 0


def test_cli_output(capsys):
    main(['[["9.99", 2]]', "--coupon", "FIVEOFF", "--tax", "10"])
    assert capsys.readouterr().out.strip() == "16.48"


def _calls_calc_total(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "calc_total" for a in node.names):
            names.add(next(a.asname or a.name for a in node.names if a.name == "calc_total"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and (f.id == "calc_total" or f.id in names):
                return True
            if isinstance(f, ast.Attribute) and f.attr == "calc_total":
                return True
    return False


def test_no_internal_callers():
    offenders = []
    for path in PKG.rglob("*.py"):
        if path.name in ("pricing.py", "__init__.py"):
            continue
        if _calls_calc_total(ast.parse(path.read_text())):
            offenders.append(path.name)
    assert offenders == []


def test_coupon_edge_cases_unchanged():
    assert pricing.order_total([("3.10", 1)], coupon="FIVEOFF") == Decimal("0.00")
    assert pricing.order_total([], tax_rate="22") == Decimal("0.00")
    assert pricing.order_total([("0.125", 1)]) == Decimal("0.13")
