#!/bin/bash
# usage: agentrun.sh MODEL_ID [THINKING] [N]  - run pi N times on a fresh copy of the fixture, report time + tests
# MODEL_ID e.g. collective/david-birks/mistral-5-nano-95b-a7b
set -u
NC=$(cd "$(dirname "$0")" && pwd); WORK=${WORK:-${TMPDIR:-/tmp}}
M=$1; TH=${2:-medium}; N=${3:-2}
PROMPT='In this repo, make all tests in tests/ pass. Read README.md for the spec. Fix the bug in total_value and find, implement parse_csv and reorder_report in invlib/inventory.py. Do not edit the tests. Run uv run -q --with pytest python -m pytest -q to check, and stop when it passes.'
for i in $(seq 1 "$N"); do
  W=$(mktemp -d "$WORK/agentrun.XXXX"); cp -r "$NC/agentfix/." "$W/"; touch "$W/invlib/__init__.py"
  t0=$(date +%s)
  (cd "$W" && timeout 1200 bash -lic "pi -p --no-session --model '$M:$TH' \"\$0\"" "$PROMPT" < /dev/null > "$W/pi.log" 2>&1)
  rc=$?; t1=$(date +%s)
  res=$(cd "$W" && uv run -q --with pytest python -m pytest -q 2>&1 | tail -1)
  tests_ok=$(cd "$W" && diff -rq -x __pycache__ "$NC/agentfix/tests" tests >/dev/null && echo untouched || echo EDITED)
  echo "$M:$TH run $i: $((t1 - t0))s rc=$rc  pytest: $res  tests $tests_ok  ($W)"
done
