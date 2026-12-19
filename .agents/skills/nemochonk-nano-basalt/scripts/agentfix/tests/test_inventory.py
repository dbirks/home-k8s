import pytest

from invlib.inventory import Item, find, parse_csv, reorder_report, total_value

ITEMS = [
    Item("A1", "bolt", 3, 0.25),
    Item("B2", "nut", 10, 0.1),
    Item("C3", "washer", 0, 0.05),
    Item("D4", "gear", 3, 12.5),
]


def test_total_value():
    assert total_value(ITEMS) == round(3 * 0.25 + 10 * 0.1 + 0 + 3 * 12.5, 2)
    assert total_value([]) == 0


def test_find_case_insensitive():
    assert find(ITEMS, "b2").name == "nut"
    assert find(ITEMS, "zz") is None


def test_parse_csv(tmp_path):
    p = tmp_path / "inv.csv"
    p.write_text(
        "name, sku ,unit_cost,qty\n"
        "# comment line\n"
        "\n"
        '"bolt, hex", A1 , 0.25, 3\n'
        "  nut,B2,0.10,10\n"
    )
    items = parse_csv(p)
    assert items == [Item("A1", "bolt, hex", 3, 0.25), Item("B2", "nut", 10, 0.1)]


def test_parse_csv_bad_line(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("sku,name,qty,unit_cost\nA1,bolt,3,0.25\n\nB2,nut,ten,0.1\n")
    with pytest.raises(ValueError, match="line 4"):
        parse_csv(p)


def test_reorder_report():
    rows = reorder_report(ITEMS, 5)
    assert [r["sku"] for r in rows] == ["C3", "A1", "D4"]
    assert rows[0] == {"sku": "C3", "name": "washer", "qty": 0, "short": 5}


def test_reorder_report_lead_days():
    rows = reorder_report(ITEMS, 5, lead_days={"D4": 7})
    assert [r["sku"] for r in rows] == ["D4", "C3", "A1"]
    assert rows[0]["lead_days"] == 7 and rows[1]["lead_days"] is None
