"""A slash-command catalog belongs to the profile and platform that built it."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from agent import skill_catalog, skill_commands, skill_utils
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@contextmanager
def _at(profile):
    token = set_hermes_home_override(profile)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_utils, "get_external_skills_dirs", lambda: [])
    monkeypatch.setattr(skill_commands, "_skill_commands", {})
    monkeypatch.setattr(skill_commands, "_skill_commands_roots", ())
    monkeypatch.setattr(skill_commands, "_skill_commands_platform", None)
    homes = {}
    for name in ("red", "blue"):
        home = homes[name] = tmp_path / name
        for slug in ("monthly-review", name + "-only"):
            root = home / "skills" / slug
            root.mkdir(parents=True)
            (root / "SKILL.md").write_text(
                f"---\nname: {slug}\ndescription: {name} guide\n---\nPrivate to {name}.\n"
            )
    return homes


def _check(rows, name):
    assert set(rows) == {"/monthly-review", "/" + name + "-only"}
    assert rows["/monthly-review"]["description"] == name + " guide"
    for row in rows.values():
        assert f"/{name}/skills/" in row["skill_md_path"]


@pytest.mark.parametrize("first,second", [("red", "blue"), ("blue", "red")])
def test_overlapping_scans_keep_whole_private_results(
    profiles, monkeypatch, first, second
):
    # Begin the second scan once the first has collected its entries. Finish
    # the first while the second is paused immediately before publication.
    waiting = {name: threading.Event() for name in profiles}
    resume = {name: threading.Event() for name in profiles}
    original = skill_catalog.resolve_skill_catalog

    def pause(entries, roots):
        name = roots[0].parent.name
        waiting[name].set()
        assert resume[name].wait(5)
        return original(entries, roots)

    monkeypatch.setattr(skill_catalog, "resolve_skill_catalog", pause)

    def read(name):
        with _at(profiles[name]):
            return skill_commands.get_skill_commands()

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            a = pool.submit(read, first)
            assert waiting[first].wait(5)
            b = pool.submit(read, second)
            assert waiting[second].wait(5)
            resume[first].set()
            rows = a.result(timeout=5)
            _check(rows, first)
        finally:
            for gate in resume.values():
                gate.set()
        _check(b.result(timeout=5), second)
        _check(rows, first)
    _check(read(second), second)
    _check(read(first), first)


def test_reload_never_reports_removed_entries_from_another_profile(profiles):
    with _at(profiles["red"]):
        _check(skill_commands.get_skill_commands(), "red")
    with _at(profiles["blue"]):
        diff = skill_commands.reload_skills()
        assert diff["removed"] == []
        assert diff["unchanged"] == []
        assert {row["name"] for row in diff["added"]} == {"blue-only", "monthly-review"}
        _check(skill_commands.get_skill_commands(), "blue")


def test_platform_change_does_not_publish_another_platforms_removed_skills(
    profiles, monkeypatch
):
    from tools import skills_tool

    with _at(profiles["red"]):
        monkeypatch.setenv("HERMES_PLATFORM", "cli")
        _check(skill_commands.get_skill_commands(), "red")
        monkeypatch.setenv("HERMES_PLATFORM", "telegram")
        monkeypatch.setattr(
            skills_tool, "_get_disabled_skill_names", lambda: {"red-only"}
        )
        diff = skill_commands.reload_skills()
        assert diff["removed"] == []
        assert list(skill_commands.get_skill_commands()) == ["/monthly-review"]


def test_failed_rescan_discards_partial_entries_and_retries_the_next_lookup(
    profiles, monkeypatch
):
    original = skill_catalog.resolve_skill_catalog

    def incomplete(entries, roots):
        yield next(iter(original(entries, roots)))
        raise OSError("Interrupted scan")

    with _at(profiles["red"]):
        original_results = skill_commands.get_skill_commands()
        with monkeypatch.context() as patch:
            patch.setattr(skill_catalog, "resolve_skill_catalog", incomplete)
            assert skill_commands.scan_skill_commands() == {}
        _check(original_results, "red")
        _check(skill_commands.get_skill_commands(), "red")
