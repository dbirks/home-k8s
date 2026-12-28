import pytest

from routecfg.parser import ParseError, parse


def test_basic_parse_comments_and_method_normalization():
    routes = parse(
        """# leading comment
; another comment
[route api] ; section comment
match = /api/*
methods = get, post # methods comment
upstream = api:8000
weight = 42
"""
    )
    route = routes["api"]
    assert route.matches == ("/api/*",)
    assert route.methods == frozenset({"GET", "POST"})
    assert route.upstream == "api:8000"
    assert route.weight == 42


def test_unknown_key_error_has_line_number():
    with pytest.raises(ParseError) as error:
        parse("[route api]\nmatch = /api/*\nmethods = GET\nupstream = api:80\nbogus = x\n")
    assert error.value.line == 5
    assert "line 5" in str(error.value)


def test_invalid_weight_error_has_line_number():
    with pytest.raises(ParseError) as error:
        parse("[route api]\nmatch = /api/*\nmethods = GET\nupstream = api:80\nweight = 101\n")
    assert error.value.line == 5
    assert "between 1 and 100" in str(error.value)


def test_invalid_upstream_error_has_line_number():
    with pytest.raises(ParseError) as error:
        parse("[route api]\nmatch = /api/*\nmethods = GET\nupstream = missing-port\n")
    assert error.value.line == 4
    assert "host:port" in str(error.value)


def test_duplicate_section_error_has_line_number():
    with pytest.raises(ParseError) as error:
        parse("[route api]\n[route api]\n")
    assert error.value.line == 2
    assert "duplicate" in str(error.value)


def test_include_inherits_defaults_and_allows_overrides():
    routes = parse(
        """[route base]
match = /base/*
methods = GET
upstream = base:8000
weight = 30
[route child]
include = base
match = /child/*
upstream = child:8001
"""
    )
    child = routes["child"]
    assert child.methods == frozenset({"GET"})
    assert child.weight == 30
    assert child.matches == ("/child/*",)
    assert child.upstream == "child:8001"
    assert child.include == "base"


def test_include_cycle_detection_handles_three_sections():
    with pytest.raises(ParseError) as error:
        parse("[route a]\ninclude = b\n[route b]\ninclude = c\n[route c]\ninclude = a\n")
    assert "cycle" in str(error.value)
    assert "line" in str(error.value)


def test_unknown_include_error_has_include_line():
    with pytest.raises(ParseError) as error:
        parse("[route a]\ninclude = missing\n")
    assert error.value.line == 2
    assert "unknown include" in str(error.value)


def test_continuation_preserves_space_between_patterns():
    routes = parse(
        """[route assets]
match = /assets/ \\
        *.css
methods = GET
upstream = assets:8080
"""
    )
    assert routes["assets"].matches == ("/assets/", "*.css")


def test_wildcard_methods_are_supported():
    routes = parse(
        """[route all]
match = /*
methods = *
upstream = all:8080
"""
    )
    assert routes["all"].allows("DELETE")


def test_missing_required_key_reports_section_line():
    with pytest.raises(ParseError) as error:
        parse("[route incomplete]\nmatch = /incomplete/*\n")
    assert error.value.line == 1
    assert "missing required key" in str(error.value)


def test_empty_config_has_no_routes():
    assert parse("# only a comment\n; another\n") == {}
