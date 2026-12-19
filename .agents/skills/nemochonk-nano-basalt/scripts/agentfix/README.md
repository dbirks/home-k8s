# invlib

`invlib/inventory.py` holds a small inventory library. Tests live in `tests/` and run with
`uv run -q --with pytest python -m pytest -q`.

## parse_csv(path)

Reads a CSV file with a header row `sku,name,qty,unit_cost` (columns may appear in any order) and
returns a list of `Item`. Rules:

- Strip whitespace around every field.
- Skip blank lines and lines whose first non-space character is `#`.
- `qty` is an int, `unit_cost` a float. A row with a value that does not parse raises
  `ValueError` whose message contains the 1-based line number in the file, e.g. `line 4`.
- Names may be quoted and contain commas (standard CSV quoting).

## reorder_report(items, threshold, lead_days=None)

Returns a list of dicts `{"sku", "name", "qty", "short"}` for every item with `qty < threshold`,
where `short = threshold - qty`, sorted by `short` descending, then `sku` ascending.
If `lead_days` (a dict sku -> int) is given, add a `"lead_days"` key to each row (missing SKUs get
`None`) and sort rows with a known lead time before rows without one (keeping the order above
within each group).
