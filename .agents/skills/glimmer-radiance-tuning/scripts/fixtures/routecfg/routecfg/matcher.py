"""Select the best route for a request method and path.

A candidate must allow the request method and have at least one match pattern
that matches the request path.  Candidates are ranked by the greatest number
of literal characters in their matching patterns, then by route weight.  The
route mapping's insertion order is retained for an exact tie, making selection
deterministic without adding another ranking criterion.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Iterable, Mapping

from .parser import Route


def literal_specificity(pattern: str) -> int:
    """Return the number of literal characters in a match pattern.

    A star is a wildcard, not a literal character, and therefore does not
    contribute to specificity.
    """
    return len(pattern)


def path_matches(pattern: str, path: str) -> bool:
    """Return whether a path satisfies a route glob pattern."""
    return fnmatchcase(path, pattern)


@dataclass(frozen=True)
class Candidate:
    """A route that matches, together with its selection scores."""

    route: Route
    specificity: int
    weight: int

    def describe(self) -> str:
        """Describe the route and both values used to rank it."""
        return (
            f"{self.route.name}: specificity={self.specificity}, "
            f"weight={self.weight}, upstream={self.route.upstream}"
        )


def candidate_key(candidate: Candidate) -> tuple[int, int]:
    """Return the ordering key: specificity first, then weight."""
    return candidate.specificity, candidate.weight


class Matcher:
    """Match requests against a mapping of route names to Route values.

    The matcher does not modify its input mapping.  It is safe to reuse one
    Matcher for several requests, and each call considers all routes rather
    than stopping at the first matching section.
    """

    def __len__(self) -> int:
        """Return the number of routes available to this matcher."""
        return len(self.routes)

    def __iter__(self):
        """Iterate over routes in configuration order."""
        return iter(self.routes.values())

    def __init__(self, routes: Mapping[str, Route] | Iterable[Route]):
        if isinstance(routes, Mapping):
            self.routes = dict(routes)
        else:
            self.routes = {route.name: route for route in routes}

    def candidates(self, method: str, path: str) -> list[Candidate]:
        """Return all method- and path-compatible route candidates."""
        result: list[Candidate] = []
        for route in self.routes.values():
            if not route.allows(method):
                continue
            matching_patterns = [
                pattern for pattern in route.matches if path_matches(pattern, path)
            ]
            if not matching_patterns:
                continue
            specificity = max(
                literal_specificity(pattern) for pattern in matching_patterns
            )
            result.append(Candidate(route, specificity, route.weight))
        return result

    def ranked_candidates(self, method: str, path: str) -> list[Candidate]:
        """Return matching candidates from best to worst.

        Sorting is stable, so candidates with identical scores retain their
        original configuration order.
        """
        return sorted(
            self.candidates(method, path), key=candidate_key, reverse=True
        )

    def matching_routes(self, method: str, path: str) -> tuple[Route, ...]:
        """Return matching routes in selection order."""
        return tuple(
            candidate.route for candidate in self.ranked_candidates(method, path)
        )

    def routes_for_method(self, method: str) -> tuple[Route, ...]:
        """Return all routes allowing a method, regardless of path."""
        return tuple(route for route in self.routes.values() if route.allows(method))

    def explain(self, method: str, path: str) -> Candidate | None:
        """Return the winning candidate, or None when no route matches."""
        candidates = self.ranked_candidates(method, path)
        if not candidates:
            return None
        return candidates[0]

    def match(self, method: str, path: str) -> Route | None:
        """Return the best route: most specific, then highest weight."""
        candidate = self.explain(method, path)
        return candidate.route if candidate is not None else None


def match_route(
    routes: Mapping[str, Route] | Iterable[Route], method: str, path: str
) -> Route | None:
    """Convenience wrapper around Matcher.match."""
    return Matcher(routes).match(method, path)


def best_route(
    routes: Mapping[str, Route] | Iterable[Route], method: str, path: str
) -> Route | None:
    """Alias for match_route for callers that prefer an explicit name."""
    return match_route(routes, method, path)


__all__ = [
    "Candidate",
    "Matcher",
    "candidate_key",
    "best_route",
    "literal_specificity",
    "match_route",
    "path_matches",
]
