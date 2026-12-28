# ledger fixture

A small double-entry bookkeeping package. `Money` stores a Decimal amount and a
currency, rounds to cents using half-even rounding, and supports addition and
subtraction only within the same currency. `Account` stores dated postings and
can calculate balances by currency. `Journal` accepts transactions with at
least two lines; the signed amounts must balance independently for every
currency, and valid lines are posted to their accounts.

`trial_balance` returns currency, account, and balance mappings. Its optional
`as_of` date is inclusive. `account_balance` provides the same date behavior
for one account. `income_statement(journal, start, end)` is the feature to
implement: for the inclusive range, sum positive postings from `revenue:*`
and `expense:*` accounts by currency and return `revenue`, `expenses`, and
`net_income` (revenue minus expenses).

Run the checks from this directory with:

```sh
uv run -q --with pytest python -m pytest -q
```

The tests are the executable specification and must not be edited.
