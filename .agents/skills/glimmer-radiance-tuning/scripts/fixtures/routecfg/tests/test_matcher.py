from routecfg.matcher import Matcher, match_route
from routecfg.parser import parse


def test_exact_path_and_no_match():
    routes = parse("[route home]\nmatch = /\nmethods = GET\nupstream = home:8000\n")
    assert match_route(routes, "GET", "/").name == "home"
    assert match_route(routes, "GET", "/missing") is None


def test_method_filtering():
    routes = parse(
        "[route api]\nmatch = /api/*\nmethods = GET, POST\nupstream = api:8000\n"
    )
    assert match_route(routes, "POST", "/api/items").name == "api"
    assert match_route(routes, "PUT", "/api/items") is None


def test_wildcard_path_matching():
    routes = parse(
        "[route files]\nmatch = /files/*\nmethods = GET\nupstream = files:8000\n"
    )
    assert match_route(routes, "GET", "/files/a/b.txt").name == "files"


def test_most_specific_route_wins_before_weight():
    routes = parse(
        """[route broad]
match = /api/*
methods = GET
upstream = broad:8000
weight = 100
[route specific]
match = /api/v1/*
methods = GET
upstream = specific:8001
weight = 1
"""
    )
    assert match_route(routes, "GET", "/api/v1/users").name == "specific"


def test_weight_breaks_equal_specificity_tie():
    routes = parse(
        """[route first]
match = /api/*
methods = GET
upstream = first:8000
weight = 10
[route second]
match = /api/*
methods = GET
upstream = second:8001
weight = 20
"""
    )
    assert match_route(routes, "GET", "/api/items").name == "second"


def test_empty_routes_return_none():
    assert match_route(parse(""), "GET", "/") is None


def test_continuation_patterns_are_both_usable():
    routes = parse(
        """[route assets]
match = /assets/ \\
        *.css
methods = GET
upstream = assets:8080
"""
    )
    assert match_route(routes, "GET", "/other.css").name == "assets"


def test_specificity_does_not_count_stars():
    routes = parse(
        """[route broad]
match = /api/*/*/*/*
methods = GET
upstream = broad:8000
weight = 100
[route specific]
match = /api/v1/x/*
methods = GET
upstream = specific:8001
weight = 1
"""
    )
    assert match_route(routes, "GET", "/api/v1/x/y/z").name == "specific"


def test_literal_specificity_beats_weight():
    routes = parse(
        """[route broad]
match = /api/*/*/*/*/*
methods = GET
upstream = broad:8000
weight = 1
[route specific]
match = /api/v1/x/*
methods = GET
upstream = specific:8001
weight = 100
"""
    )
    assert match_route(routes, "GET", "/api/v1/x/y/z/w").name == "specific"


def test_wildcard_methods_match_any_method():
    routes = parse(
        """[route all]
match = /*
methods = *
upstream = all:8080
"""
    )
    assert match_route(routes, "DELETE", "/anything").name == "all"


def test_included_route_can_be_matched():
    routes = parse(
        """[route base]
match = /base/*
methods = GET
upstream = base:8000
[route child]
include = base
match = /child/*
upstream = child:8001
"""
    )
    assert match_route(routes, "GET", "/child/item").name == "child"


def test_matcher_explain_returns_winning_candidate():
    routes = parse(
        "[route api]\nmatch = /api/*\nmethods = GET\nupstream = api:8000\nweight = 7\n"
    )
    candidate = Matcher(routes).explain("GET", "/api/items")
    assert candidate is not None
    assert candidate.route.name == "api"
    assert candidate.weight == 7
