Issue #41 from the finance team, about `ledger.py` in this repository:

> The monthly report is wrong in three ways.
> 1. March 2026 shows 0.30000000000000004 where the bank says 0.30. Totals must be exact to the cent and come back as `decimal.Decimal`.
> 2. A payment booked at 2026-01-31T23:30:00Z appears in February on my laptop (I am in Rome). Months are UTC months, whatever the machine timezone is.
> 3. Refunds make the balance go DOWN. A refund row (type "refund") has a negative amount in the export, e.g. -12.50, and it is money coming back to us, so it must increase the balance by 12.50. Debit rows (type "debit") are positive amounts that decrease the balance. Credit rows (type "credit") are positive amounts that increase it.

Fix `ledger.py`. Keep the public functions and their names. Add tests for the three cases. Run the test suite with `python3 -m pytest -q` before you finish.
