"""Changing the queue: add a patch, remove one, replay everything onto a new official release.

Every change is a cherry-pick in the queue worktree. When one stops on a conflict the worktree is
left as git left it; fixing the files, `git add`, and running the same hq command again continues.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass

from . import queue as q
from .core import (EXIT_CONFLICT, EXIT_DECIDE, QUEUE, Config, Git, Stop, clone_git, official_tags, queue_git,
                   read_json, run, say, write_json)

NEXT = "hq/next"   # where a replay is built; becomes the queue when it completes
PREV = "hq/prev"   # the queue before the last replay, for `git range-diff`


def op_file(cfg: Config):
    return cfg.work / "op.json"


def removed_file(cfg: Config):
    return cfg.work / "removed.json"


def require_idle(cfg: Config, allow: str = "") -> dict | None:
    op = read_json(op_file(cfg))
    if op and op["kind"] != allow:
        raise Stop(f"`hq {op['kind']}` is unfinished: run it again to continue, or with --abort")
    return op


# ---------------------------------------------------------------- sources

@dataclass
class Source:
    label: str          # "#95733", "owner:branch" or "local"
    head: str
    base: str           # the source's own change is base..head
    title: str
    author: tuple[str, str] | None   # kept when the change is one other person's work


def fetch_upstream(git: Git, tags: bool = True) -> None:
    refs = ["+refs/heads/main:refs/remotes/origin/main"] + (["+refs/tags/v*:refs/tags/v*"] if tags else [])
    git("fetch", "--quiet", "--no-tags", "origin", *refs)


def resolve(git: Git, cfg: Config, spec: str, base: str | None) -> Source:
    """A PR number, `owner:branch` (`owner/repo:branch`), or a local commit-ish with --base."""
    pull = re.fullmatch(r"#?(\d+)", spec)
    fork = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9-]*)(?:/([A-Za-z0-9._-]+))?:(\S+)", spec)
    title = ""
    if pull:
        ref, label = f"refs/hq/pr/{pull[1]}", f"#{pull[1]}"
        git("fetch", "--quiet", "--no-tags", "origin", f"+refs/pull/{pull[1]}/head:{ref}")
        info = run(["gh", "api", f"repos/{cfg.upstream}/pulls/{pull[1]}", "--jq", ".title"], check=False)
        title = info.stdout.strip() if info.returncode == 0 else ""
    elif fork:
        owner, repo, branch = fork[1], fork[2] or cfg.upstream.split("/")[1], fork[3]
        ref = f"refs/hq/src/{owner}/{repo}/{branch}"
        label = f"{owner}:{branch}" if not fork[2] else f"{owner}/{repo}:{branch}"
        git("fetch", "--quiet", "--no-tags", f"https://github.com/{owner}/{repo}.git", f"+refs/heads/{branch}:{ref}")
    else:
        ref, label = spec, "local"
        if not base:
            raise Stop(f"{spec!r} is neither a PR number nor owner:branch; a local commit needs --base")
    head = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    base = git("rev-parse", "--verify", f"{base}^{{commit}}") if base else git("merge-base", "refs/remotes/origin/main", head)
    log = git("log", "--reverse", "--no-merges", "--format=%an%x1f%ae%x1f%s", f"{base}..{head}").splitlines()
    if not log:
        raise Stop(f"{spec}: no commits of its own on top of {base[:10]}")
    people = {tuple(line.split("\x1f")[:2]) for line in log}
    author = people.pop() if len(people) == 1 else None
    return Source(label, head, base, title or log[0].split("\x1f")[2], author)


# ---------------------------------------------------------------- picking

def in_pick(git: Git) -> bool:
    return git.ok("rev-parse", "--verify", "--quiet", "CHERRY_PICK_HEAD")


def unmerged(git: Git) -> list[str]:
    return git("diff", "--name-only", "--diff-filter=U").splitlines()


def staged_empty(git: Git) -> bool:
    return git.ok("diff", "--cached", "--quiet") and git.ok("diff", "--quiet")


def pick(git: Git, cfg: Config, sha: str, name: str, message: str | None) -> str:
    """Cherry-pick one commit onto the worktree's HEAD. Returns "ok" or "empty"; stops on a conflict."""
    if not in_pick(git):
        proc = git.proc("cherry-pick", "--allow-empty", "--keep-redundant-commits", sha, check=False)
        if proc.returncode != 0 and not in_pick(git):
            raise Stop(f"{name}: cherry-pick failed: {(proc.stderr or proc.stdout).strip()[-400:]}")
    if in_pick(git):
        files = unmerged(git)
        if files:
            shown = "\n".join(f"    {f}" for f in files[:30])
            raise Stop(f"{name} does not apply. Conflicts in:\n{shown}\n"
                       f"  Worktree: {cfg.worktree}\n"
                       "  First check whether the official code already fixes this. If the patch is still\n"
                       "  needed: resolve keeping what the patch does, `git add` the files, and run the same\n"
                       "  hq command again. To give up: run it with --abort.", EXIT_CONFLICT)
        git("-c", "core.editor=true", "cherry-pick", "--continue", check=False)
        if in_pick(git):   # nothing left to commit: the resolution emptied it
            git("cherry-pick", "--skip")
            return "empty"
    if git("rev-parse", "HEAD^{tree}") == git("rev-parse", "HEAD~1^{tree}"):
        git("reset", "--quiet", "--hard", "HEAD~1")
        return "empty"
    if message:
        git("commit", "--quiet", "--amend", "--allow-empty", "-F", "-", stdin=message)
    return "ok"


def record_removed(cfg: Config, slug: str, reason: str, last: str) -> None:
    items = read_json(removed_file(cfg), [])
    items.append({"slug": slug, "reason": reason, "last_commit": last, "date": dt.date.today().isoformat()})
    write_json(removed_file(cfg), items)


# ---------------------------------------------------------------- add

def add(cfg: Config, specs: list[str], *, name: str | None, base: str | None, no_test: str | None,
        commit: bool, abort: bool) -> None:
    """Append patches. A source is squashed to one commit holding only its own change."""
    op = require_idle(cfg, allow="add")
    git = queue_git(cfg)
    if abort:
        if in_pick(git):
            git("cherry-pick", "--abort")
        op_file(cfg).unlink(missing_ok=True)
        return say("Add aborted; the queue is as it was.")
    clone = clone_git(cfg)
    if not op:
        if git("status", "--porcelain"):
            raise Stop(f"the queue worktree has uncommitted changes: {cfg.worktree}")
        if name and len(specs) != 1:
            raise Stop("--name needs exactly one source")
        if not commit:
            fetch_upstream(clone, tags=False)
        op = {"kind": "add", "todo": [], "done": []}
        base_tag, existing = q.load(git, "HEAD")
        taken = {p.slug for p in existing}
        for spec in specs:
            op["todo"].append(_prepare(clone, cfg, spec, name, base, no_test, commit, taken, len(specs) == 1))
        write_json(op_file(cfg), op)
    while op["todo"]:
        item = op["todo"][0]
        result = pick(git, cfg, item["sha"], item["slug"], item["message"])
        op["todo"].pop(0)
        write_json(op_file(cfg), op)
        if result == "empty":
            op_file(cfg).unlink()
            raise Stop(f"{item['slug']}: nothing left to apply; this release already contains the change. "
                       "Not added.", EXIT_DECIDE)
        files, added, deleted = q.diffstat(git, "HEAD")
        say(f"✓ {item['slug']}: {files} files +{added} -{deleted}  ({item['label']})")
    op_file(cfg).unlink()
    say("Next: `hq test`, then `hq release`.")


def _prepare(clone: Git, cfg: Config, spec: str, name, base, no_test, commit: bool, taken: set[str],
             single: bool) -> dict:
    """Turn one source into a commit to cherry-pick plus the message it gets in the queue."""
    if commit:   # an already release-shaped commit (a hand port): keep it, normalise its trailers
        sha = clone("rev-parse", "--verify", f"{spec}^{{commit}}")
        raw = clone("log", "-1", "--format=%an <%ae>%x1f%cn <%ce>%x1f%B", sha).split("\x1f", 2)
        patch = q.parse(sha, *raw)
        from_ref = spec.rsplit("/", 1)[-1] if "/" in spec and q.SLUG.match(spec.rsplit("/", 1)[-1]) else ""
        slug = name or patch.slug or from_ref      # port/<name> names the patch
        sources, subject, body = patch.sources or [f"local {sha}"], patch.subject, patch.body
        label = patch.source_label if patch.sources else "local"
        declared = patch.test
        reason = patch.test_reason
    else:
        src = resolve(clone, cfg, spec, base)
        slug = name or re.sub(r"[^a-z0-9]+", "-", src.label.split(":")[-1].lower()).strip("-")
        slug = f"pr-{slug}" if slug.isdigit() else slug
        env = {**os.environ}
        if src.author and src.author != (cfg.name, cfg.email):
            env |= {"GIT_AUTHOR_NAME": src.author[0], "GIT_AUTHOR_EMAIL": src.author[1]}
        sha = clone("commit-tree", f"{src.head}^{{tree}}", "-p", src.base, "-m", "squashed source", env=env)
        sources, subject, body, label, declared, reason = [f"{src.label} {src.head}"], src.title, "", src.label, "", ""
    if not q.SLUG.match(slug or ""):
        raise Stop(f"{spec}: needs a patch name: --name <lowercase-with-dashes>")
    if slug in taken:
        raise Stop(f"{slug} is already in the queue. To take a newer version of its source: "
                   f"`hq remove {slug} --reason refresh`, then add it again.")
    taken.add(slug)
    has_tests = bool(q.test_files(q.changed_files(clone, f"{sha}~1", sha)))
    if no_test and (single or not has_tests):   # with several sources it only covers the test-less ones
        test, reason = "none", no_test
    elif declared in ("red", "none"):
        test = declared
    elif has_tests:
        test = "red"
    else:
        raise Stop(f"{slug} changes no test file, so nothing could show later that upstream fixed it. "
                   'Say why with --no-test "<reason>", or add a test to the source.')
    return {"sha": sha, "slug": slug, "label": label,
            "message": q.compose(subject, body, slug, sources, test, reason)}


# ---------------------------------------------------------------- remove

def remove(cfg: Config, slug: str, reason: str) -> None:
    git = queue_git(cfg)
    op = read_json(op_file(cfg))
    if op and op["kind"] == "sync":     # during a replay: drop the patch from what is still to do
        for item in op["todo"]:
            if item["slug"] == slug:
                if op["todo"][0] is item and in_pick(git):
                    git("cherry-pick", "--abort")
                op["todo"].remove(item)
                op["removed"].append({"slug": slug, "reason": reason})
                write_json(op_file(cfg), op)
                record_removed(cfg, slug, reason, item["sha"])
                return say(f"Removed {slug} from the replay. Its last form is commit {item['sha'][:12]} "
                           f"(still in the previous release). Run `hq sync` again to continue.")
        raise Stop(f"{slug} is not waiting in the replay")
    require_idle(cfg)
    if git("status", "--porcelain"):
        raise Stop(f"the queue worktree has uncommitted changes: {cfg.worktree}")
    _base, patches = q.load(git, "HEAD")
    patch = q.find(patches, slug)
    proc = git.proc("rebase", "--quiet", "--onto", f"{patch.sha}~1", patch.sha, QUEUE, check=False)
    if proc.returncode != 0:
        raise Stop(f"later patches build on {slug}. Resolve in {cfg.worktree}, then `git rebase --continue` "
                   "(or `git rebase --abort` to keep it).", EXIT_CONFLICT)
    record_removed(cfg, slug, reason, patch.sha)
    say(f"Removed {slug}. Its last form is commit {patch.sha[:12]}; any release that had it keeps it.")


# ---------------------------------------------------------------- sync

def newest_official(git: Git) -> str:
    tags = official_tags(git)
    if not tags:
        raise Stop("no official release tags in the work clone")
    return tags[-1]


def sync(cfg: Config, target: str | None, abort: bool) -> None:
    """Replay the queue onto the newest official release (or start an empty queue on it)."""
    op = require_idle(cfg, allow="sync")
    clone = clone_git(cfg, create=True)
    if abort:
        if not op:
            return say("Nothing to abort.")
        git = queue_git(cfg)
        if in_pick(git):
            git("cherry-pick", "--abort")
        git("checkout", "--quiet", "--force", QUEUE)
        clone("branch", "-D", NEXT, check=False)
        op_file(cfg).unlink()
        return say("Replay aborted; the queue is as it was.")
    if not op:
        fetch_upstream(clone)
        target = target or newest_official(clone)
        if target not in official_tags(clone):
            raise Stop(f"{target} is not an official stable release tag")
        if not clone.ok("rev-parse", "--verify", "--quiet", f"refs/heads/{QUEUE}"):
            clone("branch", QUEUE, f"{target}^{{commit}}")
            queue_git(cfg)
            return say(f"Started an empty queue on {target}. Add patches with `hq add`.")
        git = queue_git(cfg)
        if git("status", "--porcelain"):
            raise Stop(f"the queue worktree has uncommitted changes: {cfg.worktree}")
        base, patches = q.load(git, QUEUE)
        if base == target:
            return say(f"The queue is already on {target}, the newest official release ({len(patches)} patches).")
        problems = q.shape_problems(git, cfg, base, QUEUE, patches)
        if problems:
            raise Stop("fix the queue before moving it:\n  " + "\n  ".join(problems))
        op = {"kind": "sync", "old_base": base, "new_base": target, "old_tip": git("rev-parse", QUEUE),
              "todo": [{"sha": p.sha, "slug": p.slug} for p in patches], "done": [], "removed": []}
        write_json(op_file(cfg), op)
        git("checkout", "--quiet", "-B", NEXT, f"{target}^{{commit}}")
        say(f"→ Replaying {len(patches)} patches from {base} onto {target}…")
    git = queue_git(cfg)
    while op["todo"]:
        item = op["todo"][0]
        result = pick(git, cfg, item["sha"], item["slug"], None)
        if result == "empty":
            raise Stop(f"{item['slug']} is empty on {op['new_base']}: every line of it is already there.\n"
                       "  Either the official release took it, or an earlier patch in the queue now contains it.\n"
                       f"  Check which, then: hq remove {item['slug']} --reason \"<what you found>\"", EXIT_DECIDE)
        op["done"].append(op["todo"].pop(0))
        write_json(op_file(cfg), op)
    git("branch", "--force", PREV, op["old_tip"])
    git("checkout", "--quiet", "-B", QUEUE, NEXT)
    git("branch", "-D", NEXT)
    op_file(cfg).unlink()
    say(f"✓ Queue is now on {op['new_base']}: {len(op['done'])} patches carried"
        + (f", {len(op['removed'])} removed ({', '.join(r['slug'] for r in op['removed'])})" if op["removed"] else ""))
    say(f"  Review what the replay changed:  git -C {cfg.worktree} range-diff "
        f"{op['old_base']}..{PREV} {op['new_base']}..{QUEUE}")
    say("Next: `hq test`, then `hq release`.")


def describe_op(cfg: Config) -> str:
    op = read_json(op_file(cfg))
    if not op:
        return ""
    if op["kind"] == "sync":
        return (f"replay onto {op['new_base']} in progress: {len(op['done'])} done, {len(op['todo'])} to go "
                f"(stopped at {op['todo'][0]['slug'] if op['todo'] else 'the end'})")
    return f"add in progress: {len(op['todo'])} to go"
