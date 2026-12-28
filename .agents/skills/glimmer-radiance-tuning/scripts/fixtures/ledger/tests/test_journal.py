from datetime import date

import pytest

from ledger.journal import Journal, JournalLine
from ledger.money import Money


def test_journal_rejects_unbalanced_single_currency():
    journal = Journal()
    with pytest.raises(ValueError, match="does not balance"):
        journal.post(
            date(2026, 1, 1),
            [JournalLine("cash", Money("5")), JournalLine("equity", Money("-4"))],
        )


def test_journal_posts_balanced_transaction():
    journal = Journal()
    transaction = journal.post(
        date(2026, 1, 1),
        [JournalLine("cash", Money("5")), JournalLine("equity", Money("-5"))],
        "opening",
    )
    assert len(journal) == 1
    assert transaction.description == "opening"
    assert journal.accounts["cash"].balance() == Money("5")


def test_journal_rejects_unbalanced_currency_pair():
    journal = Journal()
    with pytest.raises(ValueError):
        journal.post(
            date(2026, 1, 1),
            [JournalLine("cash", Money("5", "USD")), JournalLine("equity", Money("-5", "EUR"))],
        )


def test_journal_rejects_offsetting_currency_errors():
    journal = Journal()
    with pytest.raises(ValueError):
        journal.post(
            date(2026, 1, 1),
            [
                JournalLine("cash", Money("5", "USD")),
                JournalLine("equity", Money("-2", "USD")),
                JournalLine("other", Money("-3", "EUR")),
            ],
        )


def test_journal_accepts_balanced_multiple_currencies():
    journal = Journal()
    journal.post(
        date(2026, 1, 1),
        [
            JournalLine("cash", Money("5", "USD")),
            JournalLine("revenue", Money("-5", "USD")),
            JournalLine("cash_eur", Money("3", "EUR")),
            JournalLine("revenue_eur", Money("-3", "EUR")),
        ],
    )
    assert len(journal.transactions) == 1
