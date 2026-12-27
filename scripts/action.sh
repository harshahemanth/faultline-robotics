#!/usr/bin/env bash
# Keep scoring, evidence upload, and the final exit code as separate action steps.
set -euo pipefail
work=$(mktemp -d "$RUNNER_TEMP/faultline.XXXXXXXX")
runner=python
if [[ "$INSTALL" == true ]]; then
  python -m venv "$work/venv"
  runner="$work/venv/bin/python"
  "$runner" -m pip install --disable-pip-version-check "$GITHUB_ACTION_PATH"
elif [[ "$INSTALL" != false ]]; then
  echo "install must be true or false" >&2
  exit 2
fi
args=(compare --gate "$RULE" --min-pairs "$MINIMUM" --out "$work/report")
args+=(--mode="${COMPARISON_MODE:-policy}")
if [[ -n "${FOLLOW_UP_SECONDS:-}" ]]; then
  args+=(--follow-up-seconds="$FOLLOW_UP_SECONDS")
fi
# Keep each body and limit as separate arguments. Split on the final space
# so a body name can contain spaces. The CLI validates the name and limit.
while IFS= read -r line; do
  if [[ -z "$line" ]]; then continue; fi
  if [[ "$line" != *" "* ]]; then
    echo "upright expects BODY MAX_TILT_RAD on each line" >&2
    exit 2
  fi
  args+=(--upright "${line% *}" "${line##* }")
done <<< "${UPRIGHT:-}"
if [[ -n "$CLIP" ]]; then
  args+=(--clip "$CLIP")
fi
status=0
"$runner" -I -m faultline_robotics.cli "${args[@]}" -- "$BASELINE" "$CANDIDATE" || status=$?
if [[ ! -s "$work/report/comparison.json" ]]; then
  echo "Faultline did not produce a comparison. Check the paths and input format." >&2
  exit 2
fi
cat "$work/report/summary.md" >> "$GITHUB_STEP_SUMMARY"
{
  echo "report=$work/report"
  echo "status=$status"
  "$runner" -I - "$work/report/comparison.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
counts = {**report["counts"], "paired": report["paired"], "total": report["total"]}
completion = report["transitions"]["completion"]
counts.update(completion_lost=completion["lost"], completion_gained=completion["gained"])
if report["mode"] == "simulator" and report["paired"]:
    pair = next(row for row in report["cases"] if not row.get("problem"))
    counts.update(simulator=True, baseline_version=pair["identity"]["version"],
                  candidate_version=pair["candidate_identity"]["version"])
if report["follow_up_seconds"] is not None:
    counts["follow_up_seconds"] = report["follow_up_seconds"]
for row in sorted(report["cases"], key=lambda r: r["change"] != "regressed"):
    if row.get("problem"):
        continue
    side = "candidate" if row["candidate"]["first_observed"] else "baseline"
    if event := row.get("first_new_constraint") or row.get("first_new_motion") or row[side]["first_observed"]:
        counts.update(side=side, step=event["step"], seconds=event["seconds"],
                      rule=event["rule"], value=event["value"], limit=event["limit"])
        break
print("verdict=" + report["verdict"])
print("counts=" + json.dumps(counts, allow_nan=False, separators=(",", ":")))
PY
} >> "$GITHUB_OUTPUT"
