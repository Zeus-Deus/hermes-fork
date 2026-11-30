# Maintaining the fork

Everything below is for the one machine that cuts releases. Clone only this branch:

```
git clone --single-branch --branch tools git@github.com:Zeus-Deus/hermes-fork.git ~/Projects/hermes-fork
```

`hq` keeps the patch queue: a local branch that is exactly an official release tag plus one
commit per patch. Nothing is public until `hq release`.

```
hq status              what is in the queue
hq doctor              read-only check: new official release? would the queue still apply?
                       are sources closed or moved? ends with what needs attention
hq add 104380          add an upstream PR (its own change, squashed to one commit)
hq add me:my-branch    add a branch from a fork
hq add --commit REV    add a finished commit (a hand port)
hq remove NAME --reason "official 0.23.6 has it"
hq sync                replay the queue onto the newest official release
hq test [--full]       checks + the patches' tests in the lab, with and without the patches
hq release             publish the tested queue as the next build
hq rehearse            repeat the install / update / back-to-official drill for a build
```

A command that stops (exit 2: a patch does not apply; 3: a decision is needed; 4: tests fail;
5: a check refuses) leaves everything where it stopped. Fix what it names and run the same
command again, or run it with `--abort`.

## When official ships a new release

```
hq doctor      # how big is the job
hq sync        # replay; stops at each patch that needs a hand
hq test
hq release
```

When `hq sync` stops on a patch, first find out whether the official release now fixes that bug.
If it does, the patch goes (`hq remove … --reason …`). If not, resolve the conflict in the queue
worktree so the patch still does what it did, `git add`, and run `hq sync` again. Devices stay on
the previous build until a new one is released, so there is never a reason to rush a resolution.

## A patch must earn its place, and leave when upstream has it

- A patch gets in after it has run in the experimental build (`hp`) for a while.
- Each patch carries tests that fail on the plain official release. `hq test` runs them there on
  every new release; when they start passing without the patch, it stops and says so.
- A patch stays until an official **release** contains the fix. A merged PR is not enough.

## What `hq release` does

1. Rechecks the queue: linear, every patch named and sourced, nothing personal in any commit,
   config and database schema versions identical to official, wire contract only grown.
2. Pushes the official base tag (unchanged) and the new build tag `v0.0.N`, and creates the
   GitHub release as a prerelease. No device sees a prerelease.
3. Rehearses that exact tag in throwaway containers: install; chats written by the build are
   read, continued and saved by plain official after switching back; everything the build stores
   is compared with what official stores for the same actions.
4. Marks the release as latest. From this moment devices are offered it.
5. Runs the update drill against the published release.

It can be interrupted at any point and run again. A tag is never moved and a number never reused.

## Test lab

Tests never run on the maintainer's own Hermes. `lab/setup-lab.sh` creates isolated containers
(rootless podman, own home, own toolchain) on this machine or another one; `lab/rt` runs a
command there against one exact commit. Set `lab_host` in `local.toml` (`"local"` or an ssh
target).

## Files

| | |
|---|---|
| `hq`, `hqlib/` | the tool (Python, standard library only); `python3 -m unittest discover -s tests` |
| `config.toml` | upstream, this repository, commit identity, the checks |
| `local.toml` | this machine only, not tracked: lab host, work clone, personal strings to refuse |
| `device/` | the three scripts above |
| `rehearse/` | the container drill |
| `lab/` | the test lab |
| `.work/` | not tracked: work clone, queue worktree, state of an unfinished command |

Agent rules for this repository are in the `hermes-fork` skill.
