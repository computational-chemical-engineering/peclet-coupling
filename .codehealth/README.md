# Code-health ratchet (rule 2, cce-code-health 0.4.1; same text in every peclet repo)

Files: `config.toml` (scoring profiles, scope, zones, `[docs]`; gate tiers where a refactor campaign added them),
`baseline.json` (scan of the commit the config landed on), `ratchet.sh` (the check), `exceptions.toml` (accepted
failures, the record of who approved them). Zones are the layers of the suite's code-health plan: `user` (U:
Python, binding TUs, examples), `host` (H: setup, launch sites, MPI plumbing), `device` (K: Kokkos kernels, found
by their macros).

Before you commit a change to source in this repo, run from the repo's work tree:

    git fetch && .codehealth/ratchet.sh            # one summary line; exit 0 pass, 1 fail, 2 tool error

It compares your work tree (commits on your branch plus uncommitted and untracked files) with the merge base of
HEAD and origin/main, over the files you touched, and fails on:

- a new brain function (a very large, very branchy function) in any zone;
- a new file smell (large or huge file, duplication) in U or H;
- a rise of the code-health debt over the touched files in any zone, U, H or K, each zone judged alone;
- an analysis error or an invalid suppression;
- a bad `exceptions.toml` (see below).

The log (`<git-dir>/codehealth-ratchet/ratchet.log`) names every failing file, function and zone. Where the repo has
the GitHub job `codehealth` (quality workflow), the same check runs on every push and pull request.

On a failure: fix it in the same change, within that change's own gates. Split the new brain function into named
stages (in a kernel: move the body whole, never reorder its arithmetic), split the file that grew a smell, and take
the debt you added back out of the code you touched. Never suppress, never re-baseline and never edit
`config.toml` to pass: the check reads the BASE's config, so an edit here does not loosen it anyway. If the fix
would change numerics or a public name, stop and ask the repo's owner.

Exceptions. When a failure is the right trade, add an entry to `.codehealth/exceptions.toml` in the same change:

    [[exception]]
    id = "2027-01-flow-scalar-reactions"      # unique in the file
    kind = "debt"                             # "debt" | "brain" | "smell"
    zone = "host"                             # user | host | device
    max_rise = 12.5                           # kind = "debt": accepted rise of that zone over the touched files
    reason = "the reaction source terms need their own pass; split planned in WO-xx"
    approved = "Desk card flow-scalar-land, 2027-01-04"   # card id, or owner session + date; never empty

For `kind = "brain"` give `name` = the function, for `kind = "smell"` `name` = the file path, instead of
`max_rise`. Only entries whose `id` is new against the base count: an exception is spent by the change that adds it
and stays in the file as the record. An accepted failure is printed as `EXCEPTION <id>: ...` and passes. A
malformed file, a missing field, an empty `approved`, a duplicate `id`, two new debt entries for one zone, or a
`max_rise` smaller than the rise fails. The summary line ends with `exceptions=<used>/<new>`.

Branches in flight. A branch whose oldest commit was authored before rule 2 started (1 January 2027) gets a NOTE
instead of a failure for a U or H debt rise until 1 February 2027 (`mode=zoned-legacy`); new brain functions, new
smells and K debt fail as before. From 1 February 2027 every branch is judged by rule 2. `mode=unzoned` means the
base predates the zones; the tool's stricter verdict is used until you rebase. A repo with a file
`.codehealth/INFORMATIONAL` reports a failing verdict as `RATCHET INFO` and exits 0.

Baseline reproduction: `codehealth scan --repo . --ref <sha> --config .codehealth/config.toml --json out.json`
(byte-identical from a checkout of the same directory name; `meta.repo` holds that name).
