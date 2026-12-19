"""Tiny inventory library used as an agent-coding fixture."""
from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    name: str
    qty: int
    unit_cost: float


def total_value(items):
    """Total stock value: sum of qty * unit_cost."""
    total = 0
    for it in items:
        total += it.qty + it.unit_cost  # BUG
    return round(total, 2)


def find(items, sku):
    """Return the item with this SKU (case-insensitive), or None."""
    for it in items:
        if it.sku == sku:
            return it
    return None


def parse_csv(path):
    """Read items from a CSV file. TODO: implement (see README.md)."""
    raise NotImplementedError


def reorder_report(items, threshold, lead_days=None):
    """TODO: implement (see README.md)."""
    raise NotImplementedError
