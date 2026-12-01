"""Unit tests for env_file.py — the KEY=VALUE parser + writer.

Kept strict: the loaders in mcp/rag/dashboard consume the exact format
written here, so any round-trip mismatch silently breaks downstream.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from getbased_agent_stack import env_file


@pytest.fixture
def tmp_env_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path / "getbased" / "env"


def test_env_file_path_honors_xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert env_file.env_file_path() == tmp_path / "getbased" / "env"


def test_parse_basic():
    out = env_file.parse_env_text("A=1\nB=2\n")
    assert out == {"A": "1", "B": "2"}


def test_parse_strips_quotes():
    out = env_file.parse_env_text('A="x"\nB=\'y\'\nC=z\n')
    assert out == {"A": "x", "B": "y", "C": "z"}


def test_parse_skips_comments_and_blanks():
    out = env_file.parse_env_text("# top\n\nA=1\n  # indented comment\nB=2\n")
    assert out == {"A": "1", "B": "2"}


def test_parse_skips_malformed():
    out = env_file.parse_env_text("NOEQUALS\n=missing_key\nA=1\n")
    assert out == {"A": "1"}


def test_parse_last_wins():
    out = env_file.parse_env_text("A=1\nA=2\nA=3\n")
    assert out == {"A": "3"}


def test_write_creates_parent_dir(tmp_env_path):
    env_file.write_env_file({"FOO": "bar"}, path=tmp_env_path)
    assert tmp_env_path.exists()
    assert tmp_env_path.parent.is_dir()


def test_write_sets_mode_0600(tmp_env_path):
    env_file.write_env_file({"FOO": "bar"}, path=tmp_env_path)
    mode = stat.S_IMODE(os.stat(tmp_env_path).st_mode)
    assert mode == 0o600


def test_write_publishes_private_complete_file(tmp_env_path, monkeypatch):
    tmp_env_path.parent.mkdir(parents=True)
    tmp_env_path.write_text("TOKEN=old\n")
    replace = os.replace
    published = []

    def check_replace(source, destination):
        source = Path(source)
        assert stat.S_IMODE(source.stat().st_mode) == 0o600
        assert source.read_text() == "TOKEN=synthetic-new\n"
        assert tmp_env_path.read_text() == "TOKEN=old\n"
        published.append(destination)
        replace(source, destination)

    monkeypatch.setattr(os, "replace", check_replace)
    env_file.write_env_file({"TOKEN": "synthetic-new"}, path=tmp_env_path, header="")
    assert published == [tmp_env_path]
    assert tmp_env_path.read_text() == "TOKEN=synthetic-new\n"


def test_write_failure_preserves_previous_file_and_cleans_temporary(tmp_env_path, monkeypatch):
    tmp_env_path.parent.mkdir(parents=True)
    tmp_env_path.write_text("TOKEN=old\n")

    def fail_replace(source, destination):
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic replacement failure"):
        env_file.write_env_file({"TOKEN": "synthetic-new"}, path=tmp_env_path)
    assert tmp_env_path.read_text() == "TOKEN=old\n"
    assert list(tmp_env_path.parent.iterdir()) == [tmp_env_path]


def test_write_does_not_follow_destination_symlink(tmp_env_path, tmp_path):
    target = tmp_path / "unrelated"
    target.write_text("retain this content")
    tmp_env_path.parent.mkdir(parents=True)
    tmp_env_path.symlink_to(target)

    env_file.write_env_file({"TOKEN": "synthetic-new"}, path=tmp_env_path, header="")
    assert target.read_text() == "retain this content"
    assert not tmp_env_path.is_symlink()
    assert tmp_env_path.read_text() == "TOKEN=synthetic-new\n"


def test_write_rejects_invalid_keys(tmp_env_path):
    with pytest.raises(ValueError, match="invalid env key"):
        env_file.write_env_file({"has space": "x"}, path=tmp_env_path)
    with pytest.raises(ValueError, match="invalid env key"):
        env_file.write_env_file({"": "x"}, path=tmp_env_path)


@pytest.mark.parametrize(
    "bad_val",
    [
        "ok\nLENS_HOST=0.0.0.0",
        "ok\rbad",
        "ok\x00bad",
        "ok\u2028LENS_HOST=0.0.0.0",
        "ok\u2029LENS_HOST=0.0.0.0",
        "ok\x0bLENS_HOST=0.0.0.0",
        "ok\x0cLENS_HOST=0.0.0.0",
        "ok\x85LENS_HOST=0.0.0.0",
    ],
)
def test_write_rejects_newline_and_nul_values(tmp_env_path, bad_val):
    with pytest.raises(ValueError, match="invalid env value"):
        env_file.write_env_file({"GETBASED_TOKEN": bad_val}, path=tmp_env_path)


def test_parse_ignores_unicode_line_separators():
    """parse_env_text must split only on physical newlines so Unicode line
    separators cannot turn part of one value into a new KEY=VALUE entry."""
    parsed = env_file.parse_env_text("GETBASED_TOKEN=abc\u2028LENS_HOST=0.0.0.0\n")
    assert "LENS_HOST" not in parsed
    assert parsed == {"GETBASED_TOKEN": "abc\u2028LENS_HOST=0.0.0.0"}


def test_roundtrip(tmp_env_path):
    data = {"A": "1", "B": "has spaces", "C": "path/with/slashes"}
    env_file.write_env_file(data, path=tmp_env_path)
    assert env_file.read_env_file(tmp_env_path) == data


def test_read_missing_file_returns_empty(tmp_path):
    assert env_file.read_env_file(tmp_path / "nonexistent") == {}


def test_set_env_var_preserves_others(tmp_env_path):
    env_file.write_env_file({"A": "1", "B": "2"}, path=tmp_env_path)
    env_file.set_env_var("B", "new", path=tmp_env_path)
    assert env_file.read_env_file(tmp_env_path) == {"A": "1", "B": "new"}


def test_set_env_var_adds_new(tmp_env_path):
    env_file.write_env_file({"A": "1"}, path=tmp_env_path)
    env_file.set_env_var("B", "2", path=tmp_env_path)
    assert env_file.read_env_file(tmp_env_path) == {"A": "1", "B": "2"}


def test_unset_env_var_idempotent(tmp_env_path):
    env_file.write_env_file({"A": "1"}, path=tmp_env_path)
    env_file.unset_env_var("DOES_NOT_EXIST", path=tmp_env_path)  # no-op
    env_file.unset_env_var("A", path=tmp_env_path)
    assert env_file.read_env_file(tmp_env_path) == {}


def test_values_with_equals_signs(tmp_env_path):
    """URLs and bearer values often contain `=`. partition(1) must not split
    them."""
    env_file.write_env_file({"URL": "https://example.com?key=v&x=y"}, path=tmp_env_path)
    out = env_file.read_env_file(tmp_env_path)
    assert out["URL"] == "https://example.com?key=v&x=y"
