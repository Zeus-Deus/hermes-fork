"""One pass over several profiles checks the in-tree catalog's files once; the next pass sees an edit."""

from __future__ import annotations

import pytest

import hermes_cli.plugin_catalog as catalog


def _entry(name: str, description: str, extra: str = "") -> str:
    return f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: {description}\n{extra}"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """An in-tree catalog whose files are old enough for a stat signature, in a fresh home."""
    import utils.files

    root = tmp_path / "plugin-catalog"
    root.mkdir()
    for name in ("alpha", "beta"):
        (root / f"{name}.yaml").write_text(_entry(name, "one"), encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(catalog, "get_catalog_dir", lambda: root)
    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _ns: False)
    return root


def test_one_pass_checks_the_catalog_files_once_and_the_next_pass_sees_an_edit(tree, monkeypatch):
    """A gateway start asks for the catalog once per served profile. Checking its thousands of files again for
    each one, beside the start's other threads, took longer than the profiles' own work."""
    import asyncio

    checked: list[str] = []
    real = catalog._read_yaml
    monkeypatch.setattr(catalog, "_read_yaml", lambda path: checked.append(path.name) or real(path))

    async def profiles():
        with catalog.one_catalog_read():
            first = await asyncio.to_thread(catalog.load_catalog)
            first[0].description = "changed by its caller"
            first[0].capabilities.requires_env.append("CHANGED")
            first.clear()
            return await asyncio.to_thread(catalog.load_catalog)

    second = asyncio.run(profiles())
    assert checked == ["alpha.yaml", "beta.yaml"]
    assert [(e.name, e.description, e.capabilities.requires_env) for e in second] == [
        ("alpha", "one", []), ("beta", "one", [])]

    (tree / "beta.yaml").write_text(_entry("beta", "two, edited"), encoding="utf-8")
    assert [e.description for e in catalog.load_catalog()] == ["one", "two, edited"]


def test_a_task_started_in_the_pass_reads_the_catalog_again_after_it(tree):
    """A platform adapter connected during the pass runs for days in a copy of its context."""
    import asyncio

    async def gateway():
        ended = asyncio.Event()

        async def adapter():
            await ended.wait()
            return [e.description for e in catalog.load_catalog()]

        with catalog.one_catalog_read():
            catalog.load_catalog()
            task = asyncio.create_task(adapter())
        (tree / "beta.yaml").write_text(_entry("beta", "two, edited"), encoding="utf-8")
        ended.set()
        return await task

    assert asyncio.run(gateway()) == ["one", "two, edited"]
