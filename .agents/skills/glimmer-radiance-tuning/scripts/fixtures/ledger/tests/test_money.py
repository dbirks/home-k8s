from decimal import Decimal

import pytest

from ledger.money import Money


def test_money_rounds_half_even():
    assert Money("2.675").amount == Decimal("2.68")


def test_money_rounds_small_half_even_value():
    assert Money("0.005").amount == Decimal("0.00")


def test_money_preserves_normalized_currency():
    assert Money("12.34", " eur ").currency == "EUR"


def test_money_add_and_subtract():
    assert Money("1.25") + Money("2.75") == Money("4.00")
    assert Money("4.00") - Money("1.25") == Money("2.75")


def test_money_rejects_currency_mismatch():
    with pytest.raises(ValueError, match="cannot combine"):
        Money("1.00", "USD") + Money("1.00", "EUR")


def test_money_equality_and_zero():
    assert Money("2.00", "USD") == Money("2", "usd")
    assert Money("0.00").is_zero()
    assert hash(Money("2.00")) == hash(Money("2", "USD"))
