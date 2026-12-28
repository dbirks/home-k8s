"""Parse the small, INI-like routing configuration used by routecfg.

The format is intentionally strict about source locations: every syntax and
validation error is a ParseError whose message starts with ``line N``.  A
section starts with ``[route name]`` and contains match, methods, upstream,
optional weight, and optional include assignments.

The parser has two distinct phases.  The first phase turns physical lines
into logical assignments, retaining the first physical line number for error
reporting.  The second phase resolves includes and validates values.  Keeping
those phases separate means an included route can supply a missing required
key without losing the source location of the assignment that supplied it.

A configuration is a sequence of route sections.  Blank lines and comments
are ignored.  Assignments outside a section, malformed section headers,
unknown keys, and duplicate keys or sections are all syntax errors.  Include
resolution is recursive and uses a stack of section names to detect cycles,
including cycles that span more than two sections.

The public parse and parse_file functions return a route mapping.  Route
values are immutable; include resolution therefore never mutates a parent
route while constructing a child route.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


class ParseError(ValueError):
    """A configuration error tied to a physical source line."""

    def __init__(self, line_number: int, message: str):
        self.line_number = line_number
        # ``line`` is a convenient short alias for callers and tests.
        self.line = line_number
        super().__init__(f"line {line_number}: {message}")


@dataclass(frozen=True)
class Route:
    """One fully resolved route definition."""

    name: str
    line: int
    matches: tuple[str, ...]
    methods: frozenset[str]
    upstream: str
    weight: int = 1
    include: str | None = None

    def allows(self, method: str) -> bool:
        """Return whether this route accepts an HTTP method."""
        normalized = method.strip().upper()
        return "*" in self.methods or normalized in self.methods

    def describe(self) -> str:
        """Return a compact, human-readable representation."""
        return (
            f"{self.name}: {' '.join(self.matches)} -> {self.upstream} "
            f"(weight {self.weight})"
        )

    @property
    def patterns(self) -> tuple[str, ...]:
        """An explicit alias for callers that prefer pattern terminology."""
        return self.matches

    @property
    def wildcard_methods(self) -> bool:
        """Whether this route accepts every HTTP method."""
        return "*" in self.methods

    @property
    def source_line(self) -> int:
        """The physical line on which this route section was declared."""
        return self.line


class Config(dict[str, Route]):
    """Route mapping with a few read-only convenience queries.

    The mapping behavior remains the primary interface: callers can use
    normal dictionary indexing, iteration, and equality checks.  These
    helpers only make common inspection tasks a little less verbose.
    """

    def names(self) -> tuple[str, ...]:
        """Return route names in configuration order."""
        return tuple(self.keys())

    def require(self, name: str) -> Route:
        """Return a named route or raise a descriptive KeyError."""
        try:
            return self[name]
        except KeyError as error:
            raise KeyError(f"unknown route {name!r}") from error

    def for_method(self, method: str) -> tuple[Route, ...]:
        """Return routes that allow the supplied method, in config order."""
        normalized = method.strip().upper()
        return tuple(route for route in self.values() if route.allows(normalized))

    def wildcard_routes(self) -> tuple[Route, ...]:
        """Return routes whose method list is the wildcard."""
        return tuple(route for route in self.values() if route.wildcard_methods)

    def as_dict(self) -> dict[str, Route]:
        """Return a plain dictionary copy for APIs expecting dict exactly."""
        return dict(self)


@dataclass
class _Section:
    """Raw assignments for one section, before include resolution."""

    name: str
    line: int
    values: dict[str, tuple[str, int]]


_SECTION_RE = re.compile(r"^\[route\s+([A-Za-z0-9_.-]+)\]$")
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_]+)\s*=\s*(.*)$")
_METHOD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_ALLOWED_KEYS = frozenset({"match", "methods", "upstream", "weight", "include"})
_REQUIRED_KEYS = ("match", "methods", "upstream")


FORMAT = """
Routing configuration grammar
=============================

A route section has this shape::

    [route example]
    match = /example/*
    methods = GET, POST
    upstream = example:8080
    weight = 10

The required keys are match, methods, and upstream.  Weight is optional and
defaults to 1.  Include is optional and names another route section.  Values
in the including section override inherited values; unspecified values are
inherited from the included route.

Match patterns are whitespace-separated.  A star in a pattern is a wildcard.
Methods are comma-separated and are normalized to uppercase.  The special
method value * means every method.  Upstream values contain one host and a
decimal port from 1 through 65535.  Weights are integers from 1 through 100.

Both # and ; introduce comments.  A backslash as the final non-comment
character continues an assignment.  The continued fragments are separated by
one space, which is important when a match value contains several patterns.

Examples of valid constructs include::

    # A route with two alternative path patterns.
    [route assets]
    match = /assets/ \\
            *.css
    methods = GET
    upstream = assets:8080

    ; A child route inherits methods and weight from base.
    [route child]
    include = base
    match = /child/*
    upstream = child:8001

Errors retain the starting physical line of a logical assignment.  Thus an
error in a continued assignment points to the line containing its first
fragment, while errors in ordinary assignments point to that assignment.
"""


def _without_comment(raw_line: str) -> str:
    """Remove a # or ; comment and surrounding whitespace.

    The format does not define escaping for comment markers inside values, so
    the first marker always starts a comment.
    """
    positions = [
        position
        for marker in ("#", ";")
        if (position := raw_line.find(marker)) >= 0
    ]
    if positions:
        raw_line = raw_line[: min(positions)]
    return raw_line.strip()


def _join_continuation(left: str, right: str) -> str:
    """Join two physical fragments of one logical assignment."""
    return left + right


def _logical_lines(text: str):
    """Yield (starting line number, logical line) pairs.

    A trailing backslash continues an assignment on the next physical line.
    Continuations are joined with one space so adjacent tokens cannot
    accidentally become one token.
    """
    buffer = ""
    start_line = 0
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = _without_comment(raw_line)
        if not line:
            continue
        if line.endswith("\\"):
            fragment = line[:-1].strip()
            if start_line == 0:
                start_line = line_number
                buffer = fragment
            else:
                buffer = _join_continuation(buffer, fragment)
            continue
        if start_line == 0:
            yield line_number, line
            continue
        yield start_line, _join_continuation(buffer, line)
        buffer = ""
        start_line = 0
    if start_line != 0:
        raise ParseError(start_line, "unterminated line continuation")


def parse(text: str) -> dict[str, Route]:
    """Parse configuration text and return routes keyed by section name."""
    return Parser().parse(text)


def parse_file(path: str | Path) -> dict[str, Route]:
    """Read and parse a UTF-8 configuration file."""
    return Parser().parse(Path(path).read_text(encoding="utf-8"))


class Parser:
    """Stateful parser with small helpers for each configuration construct."""

    def parse(self, text: str) -> dict[str, Route]:
        """Parse all sections and resolve their include graphs."""
        sections: dict[str, _Section] = {}
        current: _Section | None = None
        for line_number, line in _logical_lines(text):
            if line.startswith("["):
                current = self._parse_section(line, line_number, sections)
                continue
            if current is None:
                raise ParseError(line_number, "expected a [route name] section")
            key, value = self._parse_assignment(line, line_number)
            if key not in _ALLOWED_KEYS:
                raise ParseError(line_number, f"unknown key {key!r}")
            if key in current.values:
                raise ParseError(
                    line_number, f"duplicate key {key!r} in route {current.name!r}"
                )
            current.values[key] = (value, line_number)
        if not sections:
            return Config()
        routes: dict[str, Route] = Config()
        for name, section in sections.items():
            values = self._resolve_values(name, sections, ())
            include_entry = section.values.get("include")
            include_name = include_entry[0] if include_entry else None
            routes[name] = self._make_route(name, section.line, values, include_name)
        return routes

    def _parse_section(
        self, line: str, line_number: int, sections: dict[str, _Section]
    ) -> _Section:
        """Parse a section header and register it."""
        match = _SECTION_RE.fullmatch(line)
        if match is None:
            raise ParseError(line_number, "expected [route name]")
        name = match.group(1)
        if name in sections:
            raise ParseError(line_number, f"duplicate route section {name!r}")
        section = _Section(name=name, line=line_number, values={})
        sections[name] = section
        return section

    def _parse_assignment(self, line: str, line_number: int) -> tuple[str, str]:
        """Parse a key/value assignment without losing its source line."""
        match = _ASSIGNMENT_RE.fullmatch(line)
        if match is None:
            raise ParseError(line_number, "expected key = value")
        return match.group(1), match.group(2).strip()

    def _resolve_values(
        self,
        name: str,
        sections: dict[str, _Section],
        stack: tuple[str, ...],
    ) -> dict[str, tuple[str, int]]:
        """Recursively merge include values, with current values winning."""
        if name in stack:
            cycle = " -> ".join((*stack, name))
            raise ParseError(sections[name].line, f"include cycle: {cycle}")
        section = sections[name]
        include_entry = section.values.get("include")
        values: dict[str, tuple[str, int]] = {}
        if include_entry is not None:
            include_name, include_line = include_entry
            if not include_name:
                raise ParseError(include_line, "include requires a section name")
            if include_name not in sections:
                raise ParseError(
                    include_line, f"unknown include section {include_name!r}"
                )
            values = dict(
                self._resolve_values(include_name, sections, (*stack, name))
            )
        for key, entry in section.values.items():
            if key != "include":
                values[key] = entry
        return values

    def _make_route(
        self,
        name: str,
        section_line: int,
        values: dict[str, tuple[str, int]],
        include_name: str | None,
    ) -> Route:
        """Validate resolved values and construct an immutable Route."""
        for key in _REQUIRED_KEYS:
            if key not in values:
                raise ParseError(
                    section_line, f"route {name!r} is missing required key {key!r}"
                )
        matches = self._parse_matches(values["match"])
        methods = self._parse_methods(values["methods"])
        upstream = self._parse_upstream(values["upstream"])
        weight = self._parse_weight(values.get("weight", ("1", section_line)))
        return Route(
            name=name,
            line=section_line,
            matches=matches,
            methods=methods,
            upstream=upstream,
            weight=weight,
            include=include_name,
        )

    def _parse_matches(self, entry: tuple[str, int]) -> tuple[str, ...]:
        """Parse one or more space-separated glob patterns."""
        value, line_number = entry
        matches = tuple(value.split())
        if not matches:
            raise ParseError(line_number, "match requires at least one pattern")
        return matches

    def _parse_methods(self, entry: tuple[str, int]) -> frozenset[str]:
        """Parse a comma-separated method list."""
        value, line_number = entry
        if value.strip() == "*":
            raise NotImplementedError(
                f"line {line_number}: methods = * is not implemented"
            )
        raw_methods = [part.strip() for part in value.split(",") if part.strip()]
        if not raw_methods:
            raise ParseError(line_number, "methods requires at least one method")
        methods = frozenset(method.upper() for method in raw_methods)
        for method in methods:
            if _METHOD_RE.fullmatch(method) is None:
                raise ParseError(line_number, f"invalid method {method!r}")
        return methods

    def _parse_upstream(self, entry: tuple[str, int]) -> str:
        """Validate and normalize a host:port upstream."""
        value, line_number = entry
        host, separator, port_text = value.rpartition(":")
        host = host.strip()
        if (
            not separator
            or not host
            or any(character.isspace() for character in host)
            or not port_text.isdigit()
        ):
            raise ParseError(line_number, "upstream must be host:port")
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ParseError(line_number, "upstream port must be between 1 and 65535")
        return f"{host}:{port}"

    def _parse_weight(self, entry: tuple[str, int]) -> int:
        """Parse the inclusive weight range 1 through 100."""
        value, line_number = entry
        try:
            weight = int(value)
        except ValueError as error:
            raise ParseError(line_number, "weight must be an integer") from error
        if not 1 <= weight <= 100:
            raise ParseError(line_number, "weight must be between 1 and 100")
        return weight


__all__ = ["Config", "FORMAT", "ParseError", "Parser", "Route", "parse", "parse_file"]
