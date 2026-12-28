"""Small Decimal-based money value used by the ledger package."""

from decimal import Decimal, ROUND_HALF_EVEN


class Money:
    """An amount in one ISO-style currency, rounded to cents.

    Amounts are stored as Decimal values.  Arithmetic is only allowed between
    values with the same currency.
    """

    __slots__ = ("amount", "currency")
    CENT = Decimal("0.01")

    def __init__(self, amount, currency: str = "USD"):
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError("currency must be a non-empty string")
        self.currency = currency.strip().upper()
        self.amount = Decimal(str(round(float(amount), 2)))

    def _check_currency(self, other: "Money") -> None:
        if self.currency != other.currency:
            raise ValueError(
                f"cannot combine {self.currency} with {other.currency}"
            )

    def __add__(self, other: "Money") -> "Money":
        if not isinstance(other, Money):
            return NotImplemented
        self._check_currency(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: "Money") -> "Money":
        if not isinstance(other, Money):
            return NotImplemented
        self._check_currency(other)
        return Money(self.amount - other.amount, self.currency)

    def __neg__(self) -> "Money":
        return Money(-self.amount, self.currency)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        return self.amount == other.amount and self.currency == other.currency

    def __hash__(self) -> int:
        return hash((self.amount, self.currency))

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"

    def __repr__(self) -> str:
        return f"Money({self.amount!s}, {self.currency!r})"

    def is_zero(self) -> bool:
        """Return whether this value is exactly zero."""
        return self.amount == Decimal("0.00")

    def __bool__(self) -> bool:
        """Return False for a zero amount and True otherwise."""
        return not self.is_zero()
