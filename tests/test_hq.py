"""hq on a miniature upstream: start a queue, add, conflict and continue, remove, replay, gates.

Run: python3 -m unittest discover -s tests   (stdlib only; makes its repositories in a temp dir)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hqlib import ops, publish  # noqa: E402
from hqlib import queue as q  # noqa: E402
from hqlib.core import (EXIT_CONFLICT, EXIT_DECIDE, QUEUE, Config, Git, Stop, base_of, clone_git,  # noqa: E402
                        official_tags, queue_git)

CONTRACT = {"methods": [{"name": "chat.send", "params": [{"name": "text"}]}],
            "components": {"schemas": {"Msg": {"properties": {"id": {}}, "required": ["id"]}}}}


def sh(cwd, *args, **env):
    import os
    return subprocess.run(args, cwd=cwd, check=True, text=True, capture_output=True, env={**os.environ, **env}).stdout.strip()


class Lab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.up = root / "upstream"
        self.up.mkdir()
        sh(self.up, "git", "init", "-q", "-b", "main")
        for key, value in (("user.name", "Up"), ("user.email", "up@example.org"), ("commit.gpgsign", "false"), ("tag.gpgsign", "false")):
            sh(self.up, "git", "config", key, value)
        self.write(self.up, "app.py", "one\ntwo\nthree\n")
        self.write(self.up, "tests/test_app.py", "def test_ok():\n    assert True\n")
        self.write(self.up, "ver.py", 'SCHEMA_VERSION = 3\n')
        self.write(self.up, "contract.json", json.dumps(CONTRACT))
        self.commit(self.up, "release 1")
        sh(self.up, "git", "tag", "-a", "v0.1.0", "-m", "v0.1.0")
        sh(self.up, "git", "tag", "-a", "v2026.1.1", "-m", "calver, not a stable tag")
        self.cfg = Config(
            upstream="up/hermes", dist="me/dist", name="Me", email="me@example.org",
            attribution=[r"(?i)co-authored-by:.*robot"], forbidden=["/home/secret"],
            constants=[{"name": "schema", "file": "ver.py", "regex": r"^SCHEMA_VERSION\s*=\s*(\d+)"}],
            frozen=["migrations/*"], watched=["ver.py"], contract="contract.json",
            clone=root / "clone", work=root / "work")
        sh(root, "git", "clone", "-q", str(self.up), str(self.cfg.clone))
        self.clone = clone_git(self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, repo, path, text):
        target = Path(repo) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, repo, message, **env):
        sh(repo, "git", "add", "-A")
        sh(repo, "git", "commit", "-q", "-m", message, **env)
        return sh(repo, "git", "rev-parse", "HEAD")

    def port(self, name, files: dict, message=None, base="v0.1.0"):
        """A finished release-shaped commit on its own branch in the work clone, like a hand port."""
        wt = Path(self.tmp.name) / f"wt-{name}"
        sh(self.cfg.clone, "git", "worktree", "add", "-q", "-b", f"port/{name}", str(wt), base)
        for path, text in files.items():
            self.write(wt, path, text)
        sha = self.commit(wt, message or f"fix: {name}")
        sh(self.cfg.clone, "git", "worktree", "remove", "--force", str(wt))
        return sha

    def start(self):
        ops.sync(self.cfg, None, abort=False)
        return queue_git(self.cfg)

    def add(self, *revs, **kw):
        args = dict(name=None, base=None, no_test=None, commit=True, abort=False)
        args.update(kw)
        ops.add(self.cfg, list(revs), **args)

    def queue(self):
        return q.load(queue_git(self.cfg), "HEAD")


class TestQueue(Lab):
    def test_start_picks_the_newest_stable_tag_and_ignores_calver(self):
        self.start()
        self.assertEqual(official_tags(self.clone), ["v0.1.0"])
        base, patches = self.queue()
        self.assertEqual((base, patches), ("v0.1.0", []))

    def test_add_keeps_author_sets_committer_and_normalises_trailers(self):
        self.start()
        sha = self.port("first", {"app.py": "one\nTWO\nthree\n", "tests/test_first.py": "def test_x():\n    assert 1\n"},
                        message="fix: first\n\nWhy.\n\nSource: https://github.com/up/hermes/pull/42\nSource-Head: abc123\n")
        sh(self.cfg.clone, "git", "commit", "--amend", "-q", "--no-edit", "--author", "Other <o@example.org>", "--allow-empty")
        self.add(sha, name="first")
        base, patches = self.queue()
        patch = patches[0]
        self.assertEqual((patch.slug, patch.sources, patch.test), ("first", ["#42 abc123"], "red"))
        self.assertEqual(patch.committer, "Me <me@example.org>")
        self.assertIn("Why.", patch.body)
        self.assertNotIn("Source-Head", patch.body.replace("Fork-Source", ""))
        self.assertEqual(q.shape_problems(queue_git(self.cfg), self.cfg, base, "HEAD", patches), [])

    def test_a_patch_without_tests_needs_a_stated_reason(self):
        self.start()
        sha = self.port("docs", {"README": "hello\n"})
        with self.assertRaises(Stop):
            self.add(sha, name="docs")
        self.add(sha, name="docs", no_test="documentation only")
        self.assertEqual(self.queue()[1][0].test_reason, "documentation only")

    def test_conflict_stops_with_exit_2_and_continues_after_resolution(self):
        git = self.start()
        a = self.port("a", {"app.py": "one\nA\nthree\n", "tests/test_a.py": "x = 1\n"})
        b = self.port("b", {"app.py": "one\nB\nthree\n", "tests/test_b.py": "x = 1\n"})
        self.add(a, name="a")
        with self.assertRaises(Stop) as stop:
            self.add(b, name="b")
        self.assertEqual(stop.exception.code, EXIT_CONFLICT)
        self.assertIn("app.py", str(stop.exception))
        with self.assertRaises(Stop):          # another command refuses while this one is open
            ops.remove(self.cfg, "a", "x")
        self.write(self.cfg.worktree, "app.py", "one\nA and B\nthree\n")
        git("add", "app.py")
        self.add()                             # the same command again continues
        base, patches = self.queue()
        self.assertEqual([p.slug for p in patches], ["a", "b"])
        self.assertEqual(patches[1].test, "red")
        self.assertEqual((self.cfg.worktree / "app.py").read_text(), "one\nA and B\nthree\n")

    def test_abort_restores_the_queue(self):
        self.start()
        a = self.port("a", {"app.py": "one\nA\nthree\n", "tests/test_a.py": "x = 1\n"})
        b = self.port("b", {"app.py": "one\nB\nthree\n", "tests/test_b.py": "x = 1\n"})
        self.add(a, name="a")
        with self.assertRaises(Stop):
            self.add(b, name="b")
        self.add(abort=True)
        self.assertEqual([p.slug for p in self.queue()[1]], ["a"])
        self.assertEqual(queue_git(self.cfg)("status", "--porcelain"), "")

    def test_remove_drops_one_commit_and_records_why(self):
        self.start()
        a = self.port("a", {"a.txt": "a\n", "tests/test_a.py": "x = 1\n"})
        self.port("b", {"b.txt": "b\n", "tests/test_b.py": "x = 1\n"})
        self.add("port/a", "port/b")           # port/<name> names the patch
        with self.assertRaises(Stop):
            self.add(a, name="a")              # already in
        ops.remove(self.cfg, "a", "upstream fixed it")
        self.assertEqual([p.slug for p in self.queue()[1]], ["b"])
        self.assertFalse((self.cfg.worktree / "a.txt").exists())
        removed = json.loads(ops.removed_file(self.cfg).read_text())
        self.assertEqual((removed[0]["slug"], removed[0]["reason"]), ("a", "upstream fixed it"))


class TestReplay(Lab):
    def release2(self, files):
        for path, text in files.items():
            self.write(self.up, path, text)
        self.commit(self.up, "release 2")
        sh(self.up, "git", "tag", "-a", "v0.2.0", "-m", "v0.2.0")

    def seed(self):
        self.start()
        self.port("a", {"a.txt": "a\n", "tests/test_a.py": "x = 1\n"})
        self.port("b", {"app.py": "one\nB\nthree\n", "tests/test_b.py": "x = 1\n"})
        self.port("c", {"c.txt": "c\n", "tests/test_c.py": "x = 1\n"})
        self.add("port/a", "port/b", "port/c")

    def test_replay_carries_patches_onto_the_new_release(self):
        self.seed()
        self.release2({"new.txt": "upstream\n"})
        ops.sync(self.cfg, None, abort=False)
        base, patches = self.queue()
        self.assertEqual((base, [p.slug for p in patches]), ("v0.2.0", ["a", "b", "c"]))
        self.assertTrue((self.cfg.worktree / "new.txt").exists())
        self.assertEqual(base_of(self.clone, ops.PREV), "v0.1.0")
        ops.sync(self.cfg, None, abort=False)   # nothing to do the second time
        self.assertEqual(self.queue()[0], "v0.2.0")

    def test_a_patch_upstream_took_stops_for_a_decision_and_is_never_dropped_silently(self):
        self.seed()
        self.release2({"a.txt": "a\n", "tests/test_a.py": "x = 1\n"})
        with self.assertRaises(Stop) as stop:
            ops.sync(self.cfg, None, abort=False)
        self.assertEqual(stop.exception.code, EXIT_DECIDE)
        self.assertIn("a is empty", str(stop.exception))
        with self.assertRaises(Stop):           # running it again asks again
            ops.sync(self.cfg, None, abort=False)
        ops.remove(self.cfg, "a", "in official v0.2.0")
        ops.sync(self.cfg, None, abort=False)
        self.assertEqual([p.slug for p in self.queue()[1]], ["b", "c"])

    def test_a_conflicting_patch_can_be_resolved_or_the_replay_aborted(self):
        self.seed()
        self.release2({"app.py": "ONE\nupstream\nthree\n"})
        with self.assertRaises(Stop) as stop:
            ops.sync(self.cfg, None, abort=False)
        self.assertEqual(stop.exception.code, EXIT_CONFLICT)
        ops.sync(self.cfg, None, abort=True)
        self.assertEqual((self.queue()[0], [p.slug for p in self.queue()[1]]), ("v0.1.0", ["a", "b", "c"]))
        with self.assertRaises(Stop):
            ops.sync(self.cfg, None, abort=False)
        self.write(self.cfg.worktree, "app.py", "ONE\nupstream B\nthree\n")
        queue_git(self.cfg)("add", "app.py")
        ops.sync(self.cfg, None, abort=False)
        base, patches = self.queue()
        self.assertEqual((base, [p.slug for p in patches]), ("v0.2.0", ["a", "b", "c"]))
        self.assertEqual(queue_git(self.cfg)("rev-parse", "--abbrev-ref", "HEAD"), QUEUE)


class TestGates(Lab):
    def checks(self):
        git = queue_git(self.cfg)
        base, patches = q.load(git, "HEAD")
        return (q.shape_problems(git, self.cfg, base, "HEAD", patches), q.hygiene_problems(git, self.cfg, patches),
                *q.gate_problems(git, self.cfg, base, "HEAD"))

    def test_clean_queue_passes(self):
        self.start()
        self.add(self.port("a", {"a.txt": "a\n", "tests/test_a.py": "x = 1\n"}), name="a")
        self.assertEqual(self.checks(), ([], [], [], []))

    def test_schema_version_change_and_migration_are_refused_and_watched_paths_noted(self):
        self.start()
        self.add(self.port("bump", {"ver.py": "SCHEMA_VERSION = 4\n", "migrations/004.sql": "x\n", "tests/test_m.py": "x = 1\n"}), name="bump")
        _shape, _hyg, refuse, notes = self.checks()
        self.assertTrue(any("schema changed 3 → 4" in r for r in refuse), refuse)
        self.assertTrue(any("migrations/004.sql" in r for r in refuse), refuse)
        self.assertTrue(any(n.startswith("ver.py") for n in notes), notes)

    def test_contract_may_grow_but_not_change_or_require_more(self):
        self.start()
        grown = json.loads(json.dumps(CONTRACT))
        grown["methods"].append({"name": "chat.extra", "params": []})
        grown["components"]["schemas"]["Msg"]["properties"]["note"] = {}
        self.add(self.port("grow", {"contract.json": json.dumps(grown), "tests/test_g.py": "x = 1\n"}), name="grow")
        _s, _h, refuse, notes = self.checks()
        self.assertEqual(refuse, [])
        self.assertEqual(len(notes), 2)
        broken = json.loads(json.dumps(grown))
        broken["components"]["schemas"]["Msg"]["required"].append("note")
        del broken["methods"][0]
        self.add(self.port("break", {"contract.json": json.dumps(broken), "tests/test_b.py": "x = 1\n"}, base="port/grow"), name="break")
        _s, _h, refuse, _n = self.checks()
        self.assertTrue(any("newly required" in r for r in refuse), refuse)
        self.assertTrue(any("chat.send" in r and "removed" in r for r in refuse), refuse)

    def test_personal_strings_and_ai_attribution_are_caught_in_any_commit(self):
        self.start()
        leak = self.port("leak", {"a.txt": "log at /home/secret/x\n", "tests/test_a.py": "x = 1\n"},
                         message="fix: leak\n\nCo-authored-by: Robot <r@example.org>\n")
        self.add(leak, name="leak")
        _s, hygiene, _r, _n = self.checks()
        self.assertTrue(any("added lines" in h for h in hygiene), hygiene)
        self.assertTrue(any("commit message" in h for h in hygiene), hygiene)

    def test_notes_list_patches_and_changes_since_the_previous_build(self):
        self.start()
        self.add(self.port("a", {"a.txt": "a\n", "tests/test_a.py": "x = 1\n"},
                           message="fix: a\n\nSource: https://github.com/up/hermes/pull/7\nSource-Head: f00\n"), name="a")
        git = queue_git(self.cfg)
        base, patches = q.load(git, "HEAD")
        old = [q.Patch("0" * 40, "fix: gone", "", "", "", slug="gone", sources=["x:y 1"])]
        ops.record_removed(self.cfg, "gone", "official has it", "0" * 40)
        text = publish.notes(self.cfg, git, base, patches, 2, old)
        self.assertIn("[#7](https://github.com/up/hermes/pull/7)", text)
        self.assertIn("Added: fix: a", text)
        self.assertIn("Removed: fix: gone (official has it)", text)
        self.assertEqual(publish.build_tags(["v0.0.10", "v0.0.2", "v0.1.0", "v0.0.x"]), ["v0.0.2", "v0.0.10"])


class TestLanding(Lab):
    def test_official_readme_is_kept_whole_below_the_fork_section_with_links_made_absolute(self):
        self.write(self.up, "README.md", '<img src="assets/b.png"> [guide](docs/g.md) [x](https://e.org) [top](#a)\n')
        self.commit(self.up, "readme")
        sh(self.up, "git", "tag", "-a", "v0.1.1", "-m", "v0.1.1")
        git = self.start()
        text = publish.landing_readme(self.cfg, git, "v0.1.1")
        intro = (publish.ROOT / "README.fork.md").read_text().rstrip()
        self.assertTrue(text.startswith(intro))
        self.assertIn('src="https://raw.githubusercontent.com/up/hermes/v0.1.1/assets/b.png"', text)
        self.assertIn("[guide](https://github.com/up/hermes/blob/v0.1.1/docs/g.md)", text)
        self.assertIn("[x](https://e.org) [top](#a)", text)


if __name__ == "__main__":
    unittest.main()
