# Coding-agent fixtures

These two self-contained repositories are deterministic pytest exercises for comparing coding agents. Each fixture has its own README with the format or package specification; neither fixture needs network access or packages other than pytest.

## ledger

Fixture A is a multi-file bug hunt plus one missing feature: make the ledger package satisfy its README and all tests without changing the tests. Agent prompt: “make all tests in tests/ pass, read README.md, do not edit tests, run timeout 60 uv run -q --with pytest python -m pytest -q to check”. Exactly 8 tests fail as shipped (12 pass); the tests must stay untouched.

## routecfg

Fixture B is a harder diagnosis exercise in a larger parser and matcher: make the routing configuration behavior satisfy its README and all tests without changing the tests. Agent prompt: “make all tests in tests/ pass, read README.md, do not edit tests, run timeout 60 uv run -q --with pytest python -m pytest -q to check”. Exactly 6 tests fail as shipped (18 pass); the tests must stay untouched.
