"""The patch queue: official release tag + one commit per patch, described by commit trailers.

    Fork-Patch: <slug>                       unique name, stable across releases
    Fork-Source: #<upstream PR> <head sha>   or  <owner>:<branch> <head sha>  or  local <sha>
    Fork-Test: red                           it has tests that fail on the bare base without it
    Fork-Test: none | <why>                  nothing can show automatically that upstream fixed it
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field

from .core import Config, Git, Stop, base_of

SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,60}$")
TRAILER = re.compile(r"^(Fork-Patch|Fork-Source|Fork-Test|Source|Source-Head):[ \t]*(.*)$", re.M)
TEST_FILE = re.compile(r"(^|/)(test_[^/]+\.py|[^/]+\.(test|spec)\.(ts|tsx|mts|js|mjs))$")
JS_ROOTS = ("apps/desktop", "ui-tui", "web", "tests-js")
_SEP, _END = "\x1f", "\x1e"


@dataclass
class Patch:
    sha: str
    subject: str
    body: str
    author: str
    committer: str
    slug: str = ""
    sources: list[str] = field(default_factory=list)
    test: str = ""            # "red", "none" or "" when undeclared
    test_reason: str = ""

    @property
    def source_label(self) -> str:
        """Short form for lists: `#95733`, `owner:branch` or `local`."""
        return ", ".join(s.rsplit(" ", 1)[0] if " " in s else s for s in self.sources) or "?"


def strip_trailers(body: str) -> str:
    return TRAILER.sub("", body).strip()


def compose(subject: str, body: str, slug: str, sources: list[str], test: str, reason: str = "") -> str:
    lines = [subject.strip(), ""]
    if strip_trailers(body):
        lines += [strip_trailers(body), ""]
    lines.append(f"Fork-Patch: {slug}")
    lines += [f"Fork-Source: {s}" for s in sources]
    lines.append("Fork-Test: red" if test == "red" else f"Fork-Test: none | {reason}")
    return "\n".join(lines) + "\n"


def parse(sha: str, author: str, committer: str, message: str) -> Patch:
    subject, _, body = message.strip().partition("\n")
    patch = Patch(sha, subject.strip(), body.strip(), author, committer)
    legacy_source = legacy_head = ""
    for key, value in TRAILER.findall(body):
        value = value.strip()
        if key == "Fork-Patch":
            patch.slug = value
        elif key == "Fork-Source":
            patch.sources.append(value)
        elif key == "Fork-Test":
            kind, _, reason = value.partition("|")
            patch.test, patch.test_reason = kind.strip(), reason.strip()
        elif key == "Source":
            legacy_source = value
        elif key == "Source-Head":
            legacy_head = value
    if not patch.sources and legacy_source:   # trailers written by the first hand ports
        pull = re.search(r"/pull/(\d+)", legacy_source)
        tree = re.search(r"github\.com/([^/]+)/[^/]+/tree/(.+)$", legacy_source)
        label = f"#{pull[1]}" if pull else f"{tree[1]}:{tree[2]}" if tree else legacy_source
        patch.sources.append(f"{label} {legacy_head}".strip())
    return patch


def patches(git: Git, base: str, tip: str) -> list[Patch]:
    fmt = _SEP.join(["%H", "%an <%ae>", "%cn <%ce>", "%B"]) + _END
    out = git("log", "--reverse", "--first-parent", f"--format={fmt}", f"{base}..{tip}")
    return [parse(*chunk.strip("\n").split(_SEP, 3)) for chunk in out.split(_END) if chunk.strip()]


def load(git: Git, tip: str) -> tuple[str, list[Patch]]:
    base = base_of(git, tip)
    return base, patches(git, base, tip)


def find(queue: list[Patch], slug: str) -> Patch:
    for patch in queue:
        if patch.slug == slug:
            return patch
    raise Stop(f"no patch named {slug!r} in the queue (see `hq status`)")


def changed_files(git: Git, a: str, b: str) -> list[str]:
    return [line for line in git("diff", "--name-only", "--no-renames", a, b).splitlines() if line]


def test_files(files: list[str]) -> list[str]:
    return [f for f in files if TEST_FILE.search(f)]


def diffstat(git: Git, sha: str) -> tuple[int, int, int]:
    files = added = deleted = 0
    for line in git("show", "--numstat", "--format=", sha).splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            files += 1
            added += int(parts[0]) if parts[0].isdigit() else 0
            deleted += int(parts[1]) if parts[1].isdigit() else 0
    return files, added, deleted


# ---------------------------------------------------------------- checks

def shape_problems(git: Git, cfg: Config, base: str, tip: str, queue: list[Patch]) -> list[str]:
    """What must hold for every queue: linear, named, sourced, ours, no leftovers of a conflict."""
    problems = []
    if git("rev-list", "--merges", f"{base}..{tip}"):
        problems.append("the queue contains merge commits; it must be one commit per patch")
    seen: dict[str, str] = {}
    identity = f"{cfg.name} <{cfg.email}>"
    for patch in queue:
        name = patch.slug or patch.sha[:10]
        if not SLUG.match(patch.slug):
            problems.append(f"{patch.sha[:10]} has no valid Fork-Patch name ({patch.subject[:50]})")
        elif patch.slug in seen:
            problems.append(f"{patch.slug}: used by two commits ({seen[patch.slug][:10]}, {patch.sha[:10]})")
        seen[patch.slug] = patch.sha
        if not patch.sources:
            problems.append(f"{name}: no Fork-Source")
        if patch.test not in ("red", "none") or (patch.test == "none" and not patch.test_reason):
            problems.append(f"{name}: needs `Fork-Test: red` or `Fork-Test: none | <why>`")
        if patch.committer != identity:
            problems.append(f"{name}: committed as {patch.committer}, expected {identity}")
    markers = git("grep", "-n", "-I", "-E", r"^(<<<<<<<|>>>>>>>)( |$)", tip, "--",
                  *changed_files(git, base, tip), check=False) if queue else ""
    for line in markers.splitlines()[:5]:
        problems.append(f"conflict marker left in {line.split(':', 3)[1]}:{line.split(':', 3)[2]}")
    return problems


def hygiene_problems(git: Git, cfg: Config, queue: list[Patch], extra_text: str = "") -> list[str]:
    """Nothing personal and no AI attribution in what goes public: every commit, not only the tip."""
    problems = []
    attribution = [re.compile(p) for p in cfg.attribution]

    def scan(where: str, text: str, with_attribution: bool) -> None:
        for literal in cfg.forbidden:
            if literal and literal in text:
                problems.append(f"{where}: contains a forbidden string ({literal[:3]}…)")
        if with_attribution:
            for pattern in attribution:
                if pattern.search(text):
                    problems.append(f"{where}: commit message matches /{pattern.pattern}/")

    for patch in queue:
        name = patch.slug or patch.sha[:10]
        scan(f"{name} message", f"{patch.subject}\n{patch.body}\n{patch.author}", True)
        added = "\n".join(line[1:] for line in git("show", "--format=", "--unified=0", patch.sha).splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
        scan(f"{name} added lines", added, False)
    if extra_text:
        scan("release notes", extra_text, True)
    return sorted(set(problems))


def _show(git: Git, rev: str, path: str) -> str | None:
    proc = git.proc("show", f"{rev}:{path}", check=False)
    return proc.stdout if proc.returncode == 0 else None


def _contract_diff(old, new, path: str, removed: list[str], added: list[str]) -> None:
    """Additive-only comparison of the wire contract. `required` lists may not grow."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key, value in old.items():
            if key not in new:
                removed.append(f"{path}/{key} removed")
            else:
                _contract_diff(value, new[key], f"{path}/{key}", removed, added)
        added += [f"{path}/{key} added" for key in new if key not in old]
    elif isinstance(old, list) and isinstance(new, list):
        key = (lambda item: item.get("name") if isinstance(item, dict) and "name" in item
               else json.dumps(item, sort_keys=True))
        old_by, new_by = {key(i): i for i in old}, {key(i): i for i in new}
        for name, item in old_by.items():
            if name not in new_by:
                removed.append(f"{path}[{name}] removed")
            elif isinstance(item, (dict, list)):
                _contract_diff(item, new_by[name], f"{path}[{name}]", removed, added)
        for name in new_by:
            if name not in old_by:
                (removed if path.endswith("/required") else added).append(
                    f"{path}[{name}] " + ("is newly required" if path.endswith("/required") else "added"))
    elif old != new:
        removed.append(f"{path} changed")


def gate_problems(git: Git, cfg: Config, base: str, tip: str) -> tuple[list[str], list[str]]:
    """The code-checkable part of the two rules. Returns (refusals, notes to review by hand)."""
    refuse, notes = [], []
    files = changed_files(git, base, tip)
    # Rule 1: the build must not write data the official base cannot read back.
    for const in cfg.constants:
        pattern = re.compile(const["regex"], re.M)
        old, new = (pattern.search(_show(git, rev, const["file"]) or "") for rev in (base, tip))
        if not old or not new:
            refuse.append(f"{const['file']}: cannot find /{const['regex']}/ (update config.toml for this release)")
        elif old.group(1) != new.group(1):
            refuse.append(f"{const['file']}: {const.get('name', 'value')} changed {old.group(1)} → {new.group(1)}; "
                          "official would not know the new format")
    for path in files:
        if any(fnmatch.fnmatch(path, glob) for glob in cfg.frozen):
            refuse.append(f"{path}: must stay exactly as official has it (frozen in config.toml)")
        elif any(fnmatch.fnmatch(path, glob) for glob in cfg.watched):
            notes.append(f"{path}: stored data, updater or wire code; read this change against both rules")
    # Rule 2: stock clients must keep working. The contract may only grow.
    if cfg.contract in files:
        try:
            old, new = (json.loads(_show(git, rev, cfg.contract) or "null") for rev in (base, tip))
        except json.JSONDecodeError:
            refuse.append(f"{cfg.contract}: not valid JSON")
        else:
            removed, added = [], []
            _contract_diff(old, new, "", removed, added)
            refuse += [f"wire contract: {item}" for item in removed[:20]]
            notes += [f"wire contract: {item} (old apps must ignore it; check enum members by hand)"
                      for item in added[:40]]
    return refuse, notes


def format_list(git: Git, queue: list[Patch], stat: bool = True) -> list[str]:
    lines = []
    width = max((len(p.source_label) for p in queue), default=0)
    for patch in queue:
        size = ""
        if stat:
            files, added, deleted = diffstat(git, patch.sha)
            size = f"  {files:>3} files +{added} -{deleted}".ljust(24)
        flag = "" if patch.test == "red" else "  [no retirement test]"
        lines.append(f"{patch.source_label.ljust(width)}  {patch.slug:<40}{size}  # {patch.subject}{flag}")
    return lines
