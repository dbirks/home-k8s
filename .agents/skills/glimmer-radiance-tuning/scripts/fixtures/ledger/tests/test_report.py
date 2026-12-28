from datetime import date

from ledger.journal import Journal, JournalLine
from ledger.money import Money
from ledger.report import account_balance, income_statement, trial_balance


def make_dated_journal():
    journal = Journal()
    journal.post(
        date(2026, 1, 1),
        [JournalLine("cash", Money("10")), JournalLine("equity", Money("-10"))],
    )
    journal.post(
        date(2026, 1, 2),
        [JournalLine("cash", Money("5")), JournalLine("equity", Money("-5"))],
    )
    return journal


def test_trial_balance_includes_as_of_date():
    journal = make_dated_journal()
    balance = trial_balance(journal, as_of=date(2026, 1, 1))
    assert balance["USD"]["cash"] == Money("10")
    assert balance["USD"]["equity"] == Money("-10")


def test_account_balance_as_of_includes_date():
    journal = make_dated_journal()
    balance = account_balance(journal, "cash", as_of=date(2026, 1, 1))
    assert balance["USD"] == Money("10")


def test_trial_balance_without_date_includes_all_postings():
    journal = make_dated_journal()
    balance = trial_balance(journal)
    assert balance["USD"]["cash"] == Money("15")
    assert balance["USD"]["equity"] == Money("-15")


def make_income_journal():
    journal = Journal()
    journal.post(
        date(2026, 1, 1),
        [JournalLine("revenue:sales", Money("100")), JournalLine("cash", Money("-100"))],
    )
    journal.post(
        date(2026, 1, 15),
        [JournalLine("expense:rent", Money("30")), JournalLine("cash", Money("-30"))],
    )
    journal.post(
        date(2026, 2, 1),
        [JournalLine("revenue:sales", Money("50")), JournalLine("cash", Money("-50"))],
    )
    return journal


def test_income_statement():
    result = income_statement(
        make_income_journal(), date(2026, 1, 1), date(2026, 1, 31)
    )
    assert result["USD"]["revenue"] == Money("100")
    assert result["USD"]["expenses"] == Money("30")
    assert result["USD"]["net_income"] == Money("70")


def test_income_statement_range_is_inclusive():
    result = income_statement(
        make_income_journal(), date(2026, 1, 15), date(2026, 1, 15)
    )
    assert result["USD"]["revenue"] == Money("0")
    assert result["USD"]["expenses"] == Money("30")
    assert result["USD"]["net_income"] == Money("-30")
