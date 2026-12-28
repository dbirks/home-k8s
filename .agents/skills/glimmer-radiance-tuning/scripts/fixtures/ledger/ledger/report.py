"""Trial-balance and income-statement reports."""

from datetime import date
from decimal import Decimal

from .accounts import Account
from .journal import Journal
from .money import Money


def _postings_through(account: Account, as_of: date | None):
    """Select postings visible in a report."""
    if as_of is None:
        return list(account.postings)
    return [posting for posting in account.postings if posting.date < as_of]


def _balances(account: Account, as_of: date | None) -> dict[str, Money]:
    """Calculate currency balances for the selected postings."""
    totals: dict[str, Decimal] = {}
    for posting in _postings_through(account, as_of):
        currency = posting.amount.currency
        totals[currency] = totals.get(currency, Decimal("0.00")) + posting.amount.amount
    return {
        currency: Money(total, currency)
        for currency, total in totals.items()
    }


def trial_balance(
    journal: Journal, as_of: date | None = None
) -> dict[str, dict[str, Money]]:
    """Return currency -> account -> balance for a journal.

    When ``as_of`` is supplied, postings on that date are included and later
    postings are excluded.
    """
    result: dict[str, dict[str, Money]] = {}
    for name, account in journal.accounts.items():
        for currency, balance in _balances(account, as_of).items():
            result.setdefault(currency, {})[name] = balance
    return result


def account_balance(
    journal: Journal, account_name: str, as_of: date | None = None
) -> dict[str, Money]:
    """Return all currency balances for one account as of a date."""
    if account_name not in journal.accounts:
        raise KeyError(account_name)
    return _balances(journal.accounts[account_name], as_of)


def income_statement(
    journal: Journal, start: date, end: date
) -> dict[str, dict[str, Money]]:
    """Return revenue, expenses, and net income for an inclusive date range.

    Accounts named ``revenue:<name>`` contribute positive revenue and accounts
    named ``expense:<name>`` contribute positive expenses.  The result is
    keyed by currency and contains ``revenue``, ``expenses``, and
    ``net_income`` Money values; net income is revenue minus expenses.
    """
    raise NotImplementedError("income_statement is not implemented")
