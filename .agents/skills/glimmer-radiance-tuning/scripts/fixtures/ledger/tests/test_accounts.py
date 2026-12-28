from datetime import date

from ledger.accounts import Account, Posting
from ledger.money import Money


def test_account_posts_and_balances():
    account = Account("cash")
    account.post(Posting(date(2026, 1, 1), Money("10.00")))
    account.post(Posting(date(2026, 1, 2), Money("5.00")))
    assert account.balance() == Money("15.00")
    assert len(account) == 2


def test_account_balances_multiple_currencies():
    account = Account("cash")
    account.post(Posting(date(2026, 1, 1), Money("10.00", "USD")))
    account.post(Posting(date(2026, 1, 1), Money("3.00", "EUR")))
    assert account.balances() == {
        "USD": Money("10.00"),
        "EUR": Money("3.00", "EUR"),
    }


def test_account_as_of_excludes_future_postings():
    account = Account("cash")
    account.post(Posting(date(2026, 1, 1), Money("10.00")))
    account.post(Posting(date(2026, 1, 2), Money("5.00")))
    assert account.balance(as_of=date(2026, 1, 1)) == Money("10.00")


def test_account_balance_missing_currency_returns_zero():
    account = Account("cash")
    account.post(Posting(date(2026, 1, 1), Money("10.00", "USD")))
    assert account.balance("EUR") == Money("0.00", "EUR")
