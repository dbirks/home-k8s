"""Double-entry journal validation and posting."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .accounts import Account, Posting
from .money import Money


@dataclass(frozen=True)
class JournalLine:
    """An account and its signed amount in one transaction."""

    account: str
    amount: Money


@dataclass
class Transaction:
    """A validated transaction retained by a journal."""

    date: date
    lines: list[JournalLine]
    description: str = ""


class Journal:
    """Store transactions and the accounts they affect.

    A transaction must contain at least two lines.  For every currency, the
    signed amounts of its lines must add up to zero; currencies are never
    converted or netted against one another.
    """

    def __init__(self):
        self.accounts: dict[str, Account] = {}
        self.transactions: list[Transaction] = []

    def post(
        self,
        transaction_date: date,
        lines: list[JournalLine],
        description: str = "",
    ) -> Transaction:
        """Validate and append a transaction, then post all of its lines."""
        if len(lines) < 2:
            raise ValueError("a transaction needs at least two lines")
        for line in lines:
            if not isinstance(line, JournalLine):
                raise TypeError("lines must contain JournalLine values")
            if not isinstance(line.amount, Money):
                raise TypeError("each line amount must be Money")
            if not line.account:
                raise ValueError("account names cannot be empty")

        total = sum(
            (line.amount.amount for line in lines), Decimal("0.00")
        )
        if total != Decimal("0.00"):
            raise ValueError("transaction does not balance")

        transaction = Transaction(transaction_date, list(lines), description)
        for line in lines:
            account = self.accounts.setdefault(line.account, Account(line.account))
            account.post(Posting(transaction_date, line.amount, description))
        self.transactions.append(transaction)
        return transaction

    def __len__(self) -> int:
        return len(self.transactions)
