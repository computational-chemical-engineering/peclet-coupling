#!/usr/bin/env bash
# Code-health ratchet, rule 2 (WO-56, cce-code-health 0.4.1). The same file in every peclet repo.
#
#   .codehealth/ratchet.sh [BASE_REF]          (default origin/main; run `git fetch` first)
#
# Compares the working tree (committed and uncommitted changes, untracked files included) with the merge base of
# HEAD and BASE_REF through `codehealth diff`, over the touched in-scope files, and fails on
#   - a new brain function in any zone (user U, host H, device K),
#   - a new file smell in a file of zone U or H,
#   - a debt rise over the touched files in any zone (U, H and K, each zone judged alone),
#   - an analysis error (the file would score 0 debt and hide the checks above) or an invalid suppression,
#   - a bad .codehealth/exceptions.toml (malformed, a missing field, an empty `approved`, a duplicate `id`).
# Exceptions: an entry of .codehealth/exceptions.toml whose `id` is not in the base's copy of that file accepts one
# failure (a zone's debt rise up to `max_rise`, a named new brain function, a named file's new smell); it is printed
# as EXCEPTION and is spent by the change that adds it. A `max_rise` smaller than the rise is a failure.
# Legacy branches: when the oldest commit on the branch was authored before RULE2_EPOCH and the run is before
# RULE2_GRACE_UNTIL, a U/H debt rise is a NOTE, not a failure (mode=zoned-legacy); everything else still fails.
# `codehealth diff` reads the config of the BASE: a base without [[zones]] cannot separate the zones, so the run
# says mode=unzoned and applies the tool's own verdict instead (debt over all touched files, smells in every zone).
# With a file .codehealth/INFORMATIONAL in the work tree a failing verdict prints RATCHET INFO and exits 0.
# Prints one summary line; details in <git-dir>/codehealth-ratchet/ratchet.log. Exit 0 pass, 1 fail, 2 error.
set -u
# Rule 2 start (2027-01-01 00:00 CET) and the end of the legacy grace (2027-02-01 00:00 CET), in unix time.
# Environment variables of the same names override them FOR TESTS ONLY (the self-test); they change how strict
# this check is, never a result of the code it checks.
RULE2_EPOCH=${RULE2_EPOCH:-1798758000}
RULE2_GRACE_UNTIL=${RULE2_GRACE_UNTIL:-1801436400}
repo=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "RATCHET ERROR: not inside a git work tree"; exit 2; }
base_ref=${1:-origin/main}
ch=$HOME/.venvs/codehealth/bin/codehealth
[ -x "$ch" ] || ch=$(command -v codehealth) || { echo "RATCHET ERROR: codehealth not found"; exit 2; }
out=$(git -C "$repo" rev-parse --absolute-git-dir)/codehealth-ratchet
mkdir -p "$out" || exit 2
log=$out/ratchet.log
json=$out/diff.json
name=$(basename "$repo")
base=$(git -C "$repo" merge-base HEAD "$base_ref" 2>/dev/null) \
  || { echo "RATCHET ERROR $name: no merge base of HEAD and $base_ref"; exit 2; }
rm -f "$json"
"$ch" diff --repo "$repo" --base "$base" --json "$json" > "$log" 2>&1
rc=$?
if [ "$rc" -ge 2 ] || [ ! -s "$json" ]; then
  echo "RATCHET ERROR $name: codehealth diff exit $rc (log $log)"
  exit 2
fi
# The base's exceptions (only entries new against it count) and the branch's oldest author date (legacy rule).
base_exc=$out/exceptions.base.toml
git -C "$repo" show "$base:.codehealth/exceptions.toml" > "$base_exc" 2>/dev/null || : > "$base_exc"
oldest=$(git -C "$repo" log --format=%at "$base..HEAD" | sort -n | head -n 1)
legacy=0
if [ -n "$oldest" ] && [ "$oldest" -lt "$RULE2_EPOCH" ] && [ "$(date +%s)" -lt "$RULE2_GRACE_UNTIL" ]; then
  legacy=1
fi
info=0
[ -e "$repo/.codehealth/INFORMATIONAL" ] && info=1

# The verdict, from the diff's JSON: details to the log (stdout), the summary line to stderr.
read -r -d '' judge <<'PY'
import json
import re
import sys
import tomllib

path, name, base, version, log, exc_path, base_exc_path, legacy, info = sys.argv[1:10]
legacy, info = legacy == "1", info == "1"
d = json.load(open(path))
head, before = d["head"], d["base"]
zoned = "zones" in d
layer = {"user": "U", "host": "H", "device": "K"}
fails = []
# Failures an exception may accept: (kind, zone, names, rise, text); only kind "debt" has a rise.
conds = []

base_brains = {f["name"] for r in before.values() for f in r["functions"] if f["brain"]}
brains = {"U": 0, "H": 0, "K": 0}
for p, r in sorted(head.items()):
    for f in r["functions"]:
        if f["brain"] and f["name"] not in base_brains:
            z = f.get("zone") or "host"
            brains[layer.get(z, "H")] += 1
            conds.append(("brain", z, {f["name"], f.get("qualname", f["name"])}, None,
                          f"new brain function in {layer.get(z, 'H')}: {p}:{f['line']} {f['name']} (nloc {f['nloc']})"))

smells = {"U": 0, "H": 0, "K": 0}
other = []
for msg in d["failures"]:
    m = re.match(r"^(.*): new file smell\(s\) ", msg)
    if m:
        z = head.get(m.group(1), {}).get("zone") or "host"
        smells[layer.get(z, "H")] += 1
        if z != "device" or not zoned:
            conds.append(("smell", z, {m.group(1)}, None, f"new file smell in {layer.get(z, 'H')}: {msg}"))
        else:
            print(f"NOTE (K file smell, not a ratchet failure): {msg}")
    elif ": analysis error: " in msg or ": invalid suppression" in msg:
        fails.append(msg)
    elif msg.startswith("debt over touched files rose"):
        if not zoned:
            fails.append(f"unzoned base config, tool verdict: {msg}")
    elif ": new brain function " not in msg:
        other.append(msg)
for msg in other:
    print(f"NOTE (not a ratchet condition): {msg}")

zdebt = {}
if zoned:
    for z in ("user", "host", "device"):
        x = d["zones"].get(z, {"debt_before": 0.0, "debt_after": 0.0})
        zb, za = x["debt_before"], x["debt_after"]
        zdebt[z] = (zb, za)
        if za > zb + 1e-9:
            conds.append(("debt", z, None, za - zb, f"zone {layer[z]} debt over the touched files rose {zb:.2f} -> {za:.2f}"))
    for z, x in d["zones"].items():
        print(f"zone {layer.get(z, z)} ({z}): debt {x['debt_before']:.2f} -> {x['debt_after']:.2f}, "
              f"new brains {x['new_brains']}")


def load(p):
    """The [[exception]] entries of a file (none when it is absent), or an error text."""
    try:
        with open(p, "rb") as fh:
            entries = tomllib.load(fh).get("exception", [])
    except FileNotFoundError:
        return [], None
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as e:
        return [], str(e)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        return [], "`exception` must be an array of tables ([[exception]])"
    return entries, None


def problem(e):
    """Why an entry is invalid, or None."""
    miss = [k for k in ("id", "kind", "zone", "reason", "approved") if k not in e]
    if miss:
        return f"missing field(s) {', '.join(miss)}"
    if e["kind"] not in ("debt", "brain", "smell"):
        return f"kind {e['kind']!r} is not one of debt, brain, smell"
    if e["zone"] not in layer:
        return f"zone {e['zone']!r} is not one of user, host, device"
    for k in ("id", "reason", "approved"):
        if not isinstance(e[k], str) or not e[k].strip():
            return f"`{k}` must be a non-empty string"
    if e["kind"] == "debt":
        r = e.get("max_rise")
        if "max_rise" not in e:
            return "missing field(s) max_rise"
        if isinstance(r, bool) or not isinstance(r, (int, float)) or r < 0:
            return "`max_rise` must be a number >= 0"
    else:
        if "name" not in e:
            return "missing field(s) name"
        if not isinstance(e["name"], str) or not e["name"].strip():
            return "`name` must be a non-empty string"
    return None


# Exceptions: the work tree's file is validated whole; only ids absent from the base's file are new.
entries, err = load(exc_path)
if err:
    fails.append(f"exceptions.toml is malformed: {err}")
base_entries, base_err = load(base_exc_path)
if base_err:
    print(f"NOTE the base's exceptions.toml does not parse ({base_err}); every entry counts as new")
base_ids = {e.get("id") for e in base_entries}
seen, new = set(), []
for i, e in enumerate(entries):
    eid = e.get("id")
    tag = f"exception {eid}" if isinstance(eid, str) and eid.strip() else f"exception #{i + 1}"
    why = problem(e)
    if why is None and eid in seen:
        why = "duplicate id"
    if why:
        fails.append(f"{tag}: {why}")
        continue
    seen.add(eid)
    if eid not in base_ids:
        new.append(e)

used = set()
for kind, z, names, rise, text in conds:
    if kind == "debt":
        cover = [e for e in new if e["kind"] == "debt" and e["zone"] == z]
        if len(cover) > 1:
            fails.append(f"{text}; {len(cover)} new debt exceptions for zone {layer[z]} "
                         f"({', '.join(e['id'] for e in cover)}): give one entry with the accepted rise")
        elif cover and rise > cover[0]["max_rise"] + 1e-9:
            fails.append(f"{text}; exception {cover[0]['id']} has max_rise {cover[0]['max_rise']} < rise {rise:.2f}")
        elif cover:
            used.add(cover[0]["id"])
            print(f"EXCEPTION {cover[0]['id']}: {text} (rise {rise:.2f} <= max_rise {cover[0]['max_rise']})")
        elif legacy and z in ("user", "host"):
            print(f"NOTE (legacy branch, rule 2 grace): {text}")
        else:
            fails.append(text)
        continue
    cover = [e for e in new if e["kind"] == kind and e["zone"] == z and e["name"] in names]
    if cover:
        used.add(cover[0]["id"])
        print(f"EXCEPTION {cover[0]['id']}: {text}")
    else:
        fails.append(text)
for e in new:
    if e["id"] not in used:
        print(f"NOTE exception {e['id']} is new but accepted nothing in this run")

if zoned:
    kb, ka = zdebt["device"]
    debt = f"K_debt={kb:.1f}->{ka:.1f}"
    uh = f" U_debt={zdebt['user'][0]:.1f}->{zdebt['user'][1]:.1f} H_debt={zdebt['host'][0]:.1f}->{zdebt['host'][1]:.1f}"
    mode = "zoned-legacy" if legacy else "zoned"
else:
    debt = f"debt={d['debt_base']:.1f}->{d['debt_head']:.1f}(all)"
    uh = ""
    mode = "unzoned"
for f in fails:
    print(f"FAIL {f}")
touched = len({*head, *before})
verdict = ("INFO" if info else "FAIL") if fails else "PASS"
print(f"RATCHET {verdict} {name} base={base[:10]} touched={touched} "
      f"new_brain_U/H/K={brains['U']}/{brains['H']}/{brains['K']} new_smell_U/H={smells['U']}/{smells['H']} "
      f"{debt} mode={mode} other={len(other)} codehealth={version} log={log}{uh} exceptions={len(used)}/{len(new)}",
      file=sys.stderr)
sys.exit(1 if fails and not info else 0)
PY
version=$("$ch" --version 2>&1)
summary=$(python3 -c "$judge" "$json" "$name" "$base" "$version" "$log" "$repo/.codehealth/exceptions.toml" \
  "$base_exc" "$legacy" "$info" 2>&1 >> "$log")
rc=$?
case "$summary" in
  "RATCHET "*) echo "$summary" | tee -a "$log"; exit "$rc" ;;
  *) echo "RATCHET ERROR $name: evaluation failed (log $log)"; echo "$summary" >> "$log"; exit 2 ;;
esac
