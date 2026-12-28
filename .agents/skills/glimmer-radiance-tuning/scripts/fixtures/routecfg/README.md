# routecfg fixture

`routecfg` parses a small INI-like routing configuration. Sections are written
`[route name]`. Each route has `match`, `methods`, and `upstream` keys, plus
optional `weight` (1 through 100, default 1) and `include` keys. `match` can
contain space-separated glob patterns; `*` is a wildcard. `methods` is a
comma-separated list and also accepts `*` for every method. `upstream` is a
`host:port` pair. `#` and `;` start comments, and a trailing backslash continues
an assignment on the next line with one space between the fragments.

`include = other-section` inherits the included route's values, with values in
the including section taking precedence. Include cycles and unknown sections
are errors. All parse and validation errors include their source line number.

`Matcher` and `match_route` choose among routes that allow the request method
and match the path. The route with the most literal (non-`*`) match characters
wins; weight breaks ties between equally specific routes. If no route matches,
the result is `None`.

Run the checks from this directory with:

```sh
uv run -q --with pytest python -m pytest -q
```

The tests are the executable specification and must not be edited.
