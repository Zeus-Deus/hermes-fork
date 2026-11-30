"""Shared plumbing for hq: config, paths, git, exit codes."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Exit codes an agent can key on (README and the hermes-fork skill list the reaction to each).
EXIT_ENV = 1       # usage or environment problem
EXIT_CONFLICT = 2  # a patch does not apply; the queue worktree is left in the conflict
EXIT_DECIDE = 3    # a decision is needed (empty patch, tests pass without the patch, ...)
EXIT_TESTS = 4     # tests fail that pass on the bare base
EXIT_GATE = 5      # a gate refuses; nothing was published

# A release tag the official updater accepts: plain vX.Y.Z, major at most three digits.
STABLE_TAG = re.compile(r"^v(0|[1-9]\d{0,2})\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
BUILD_TAG = re.compile(r"^v0\.0\.([1-9]\d*)$")  # our own releases; upstream never used v0.0.x
QUEUE = "hq/queue"


class Stop(Exception):
    """Ends the command with a message and one of the exit codes above."""

    def __init__(self, message: str, code: int = EXIT_ENV):
        super().__init__(message)
        self.code = code


def say(message: str = "") -> None:
    print(message, flush=True)


def run(args, cwd=None, check=True, env=None, stdin=None) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(a) for a in args], cwd=cwd, env=env, input=stdin, text=True, capture_output=True)
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-800:]
        raise Stop(f"command failed ({proc.returncode}): {' '.join(map(str, args))}\n{detail}")
    return proc


class Git:
    """`git -C <dir>` with captured output."""

    def __init__(self, cwd: Path, env: dict | None = None):
        self.cwd, self.env = Path(cwd), env

    def __call__(self, *args, check=True, stdin=None, env=None) -> str:
        return self.proc(*args, check=check, stdin=stdin, env=env).stdout.strip()

    def proc(self, *args, check=True, stdin=None, env=None) -> subprocess.CompletedProcess:
        merged = {**os.environ, **(self.env or {}), **(env or {})}
        return run(["git", "-C", self.cwd, *args], check=check, env=merged, stdin=stdin)

    def ok(self, *args) -> bool:
        return self.proc(*args, check=False).returncode == 0


@dataclass
class Config:
    upstream: str
    dist: str
    name: str
    email: str
    attribution: list[str]            # regexes that must not appear in a commit message
    forbidden: list[str]              # literal strings that must not appear anywhere outgoing
    constants: list[dict]             # {file, regex}: captured value must equal the base's
    frozen: list[str]                 # path globs no patch may touch
    watched: list[str]                # path globs that get a "review this" note
    contract: str                     # the wire contract JSON, checked for additive-only change
    clone: Path
    lab_host: str = ""
    work: Path = field(default_factory=lambda: ROOT / ".work")

    @property
    def upstream_url(self) -> str:
        return f"https://github.com/{self.upstream}.git"

    @property
    def dist_url(self) -> str:
        return f"git@github.com:{self.dist}.git"

    @property
    def worktree(self) -> Path:
        return self.work / "queue"


def load_config(root: Path = ROOT) -> Config:
    data = tomllib.loads((root / "config.toml").read_text())
    local_file = root / "local.toml"
    local = tomllib.loads(local_file.read_text()) if local_file.exists() else {}
    work = Path(local.get("work") or root / ".work").expanduser()
    return Config(
        upstream=data["upstream"], dist=data["dist"],
        name=data["identity"]["name"], email=data["identity"]["email"],
        attribution=[*data["hygiene"].get("attribution", []), *local.get("attribution", [])],
        forbidden=[*data["hygiene"].get("forbidden", []), *local.get("forbidden", [])],
        constants=data["gates"]["constants"], frozen=data["gates"]["frozen"],
        watched=data["gates"]["watched"], contract=data["gates"]["contract"],
        clone=Path(local.get("clone") or work / "clone").expanduser(),
        lab_host=os.environ.get("HERMES_FORK_LAB_HOST") or local.get("lab_host", ""), work=work,
    )


def is_live_install(path: Path) -> bool:
    """A checkout Hermes runs from. hq must never build or test in one."""
    install = (Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "hermes-agent").resolve()
    path = path.resolve()
    return (path == install or install in path.parents
            or (path / ".hermes-bootstrap-complete").exists() or (path / "install-stamp.json").exists())


def clone_git(cfg: Config, create: bool = False) -> Git:
    """The work clone: origin = upstream. Created on first use by the commands that may."""
    if is_live_install(cfg.clone):
        raise Stop(f"{cfg.clone} is a live Hermes install; point `clone` in local.toml somewhere else")
    if not (cfg.clone / ".git").exists():
        if not create:
            raise Stop("no work clone yet: run `hq sync` first")
        say(f"→ Cloning {cfg.upstream} into {cfg.clone} (once; about 1.6 GB)…")
        cfg.clone.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--quiet", cfg.upstream_url, cfg.clone])
    git = Git(cfg.clone)
    wanted = {"user.name": cfg.name, "user.email": cfg.email, "rerere.enabled": "true",
              "rerere.autoupdate": "false", "commit.gpgsign": "false", "tag.gpgsign": "false"}
    for key, value in wanted.items():
        if git("config", "--local", "--get", key, check=False) != value:
            git("config", "--local", key, value)
    return git


def queue_git(cfg: Config) -> Git:
    """The queue worktree, where a stopped operation leaves its conflict."""
    git = clone_git(cfg)
    if not git.ok("rev-parse", "--verify", "--quiet", f"refs/heads/{QUEUE}"):
        raise Stop("no patch queue yet: run `hq sync` to start one on the newest official release")
    if not (cfg.worktree / ".git").exists():
        cfg.worktree.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "prune")
        git("worktree", "add", "--force", cfg.worktree, QUEUE)
    return Git(cfg.worktree)


def version_key(tag: str) -> tuple[int, int, int]:
    match = STABLE_TAG.match(tag)
    return tuple(int(part) for part in match.groups()) if match else (-1, -1, -1)


def official_tags(git: Git, merged: str | None = None) -> list[str]:
    """Official stable release tags in the clone, oldest first (our own v0.0.N excluded)."""
    args = ["tag", "--list", "v[0-9]*"] + (["--merged", merged] if merged else [])
    tags = [t for t in git(*args).splitlines() if STABLE_TAG.match(t) and not BUILD_TAG.match(t)]
    return sorted(tags, key=version_key)


def base_of(git: Git, rev: str = QUEUE) -> str:
    """The official release a queue is built on: the newest official tag it contains."""
    tags = official_tags(git, merged=rev)
    if not tags:
        raise Stop(f"{rev} contains no official release tag")
    return tags[-1]


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def main_guard(fn) -> None:
    try:
        fn()
    except Stop as stop:
        print(f"\n✗ {stop}", file=sys.stderr, flush=True)
        sys.exit(stop.code)
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:     # output piped into `head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
