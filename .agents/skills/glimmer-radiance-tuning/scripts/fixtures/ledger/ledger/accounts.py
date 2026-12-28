"""Accounts and their dated postings."""

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .money import Money


@dataclass
class Posting:
    """One amount applied to an account on a particular date."""

    date: date
    amount: Money
    description: str = ""


@dataclass
class Account:
    """A named collection of postings.

    ``balances`` returns a mapping keyed by currency so an account can hold
    more than one currency without implicit conversion.
    """

    name: str
    postings: list[Posting] = field(default_factory=list)

    def post(self, posting: Posting) -> None:
        """Append a posting to this account."""
        if not isinstance(posting, Posting):
            raise TypeError("posting must be a Posting")
        self.postings.append(posting)

    def balances(self, as_of: date | None = None) -> dict[str, Money]:
        """Return balances through ``as_of`` (inclusive), grouped by currency."""
        totals: dict[str, Decimal] = {}
        for posting in self.postings:
            if as_of is not None and posting.date > as_of:
                continue
            currency = posting.amount.currency
            totals[currency] = totals.get(currency, Decimal("0.00")) + posting.amount.amount
        return {
            currency: Money(total, currency)
            for currency, total in totals.items()
        }

    def balance(self, currency: str = "USD", as_of: date | None = None) -> Money:
        """Return one currency balance, or zero when there are no postings."""
        normalized = currency.strip().upper()
        return self.balances(as_of).get(normalized, Money("0", normalized))

    def __len__(self) -> int:
        return len(self.postings)

    def __iter__(self):
        """Iterate over postings in insertion order."""
        return iter(self.postings)
