"""Round-4 review regressions. Each behavior test failed on 3e97e40."""

import json
import os
import subprocess
from pathlib import Path

from conftest import git
from langchain_core.messages import ToolMessage

from futureyou import report, tools

_EMPTY = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
# Blob SHA-1 starts with e69d, the bytes contain NUL, and Git prints a binary notice.
_CRAFTED_E69D = b'pHg\x00"/\xf6\xeb'


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "README.md").write_text("base\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def _regret(path: str, start: int, end: int) -> report.Finding:
    return report.Finding(
        type="Potential regret",
        title="t",
        why="w",
        suggestion="s",
        change_path=path,
        change_start=start,
        change_end=end,
    )


def _messages(diff: str) -> list[ToolMessage]:
    payload = {"diff": diff, "status": "ok"}
    return [ToolMessage(json.dumps(payload), name="get_git_diff", tool_call_id="1")]


def _writer(path: Path, marker: Path) -> None:
    path.write_text(
        "#!/bin/sh\n"
        f"mkdir -p {marker.parent}\n"
        f"echo ran > {marker}\n"
        "printf 'POINTER\\n'\n"
    )
    path.chmod(0o755)


def test_quoted_tab_path_is_not_truncated_to_the_other_file(tmp_path):
    repo = _repo(tmp_path)
    original = "".join(f"line{i}\n" for i in range(1, 31))
    (repo / "foo").write_text(original)
    git(repo, "add", "foo")
    git(repo, "commit", "-q", "-m", "add")
    lines = original.splitlines(keepends=True)
    lines[19] = "line20 changed\n"
    (repo / "foo").write_text("".join(lines))
    tab_name = "foo\tbar.txt"
    (repo / tab_name).write_text("")
    git(repo, "add", "--", tab_name)
    result = tools.git_diff(repo)
    diff = result["diff"]
    ranges = report.diff_ranges(diff)
    assert tab_name in ranges, ranges
    assert report.validate(_regret("foo", 1, 1), _messages(diff))[0] is not None
    assert report.validate(_regret("foo", 20, 20), _messages(diff))[0] is None
    assert report.validate(_regret(tab_name, 1, 1), _messages(diff))[0] is None


def test_quoted_trailing_cr_in_a_path_is_part_of_the_name():
    name = "foo\r"
    diff = (
        'diff --git "a/foo\\r" "b/foo\\r"\n'
        "new file mode 100644\n"
        f"index 0000000000000000000000000000000000000000..{_EMPTY}\n"
    )
    ranges = report.diff_ranges(diff)
    assert name in ranges, ranges
    assert "foo" not in ranges
    assert report.validate(_regret(name, 1, 1), _messages(diff))[0] is None
    assert report.validate(_regret("foo", 1, 1), _messages(diff))[0] is not None


def test_raw_byte_and_backslashreplace_names_are_different_keys(tmp_path):
    repo = _repo(tmp_path)
    raw = b"caf" + bytes([0xE9]) + b".py"
    raw_key = os.fsdecode(raw)
    literal = "caf\\xe9.py"
    fd = os.open(repo / raw_key, os.O_CREAT | os.O_WRONLY, 0o644)
    os.write(fd, b"1\n2\n3\n4\n5\n")
    os.close(fd)
    (repo / literal).write_text("only\n")
    git(repo, "add", "--", raw_key, literal)
    git(repo, "commit", "-q", "-m", "add")
    fd = os.open(repo / raw_key, os.O_WRONLY | os.O_TRUNC, 0o644)
    os.write(fd, b"1\n2\n3\n4\nfive\n")
    os.close(fd)
    (repo / literal).write_text("changed\n")
    result = tools.git_diff(repo)
    diff = result["diff"]
    json.dumps(result)
    ranges = report.diff_ranges(diff)
    assert raw_key in ranges, ranges
    assert literal in ranges, ranges
    assert raw_key != literal
    assert report.validate(_regret(raw_key, 5, 5), _messages(diff))[0] is None
    assert report.validate(_regret(raw_key, 1, 1), _messages(diff))[0] is not None
    assert report.validate(_regret(literal, 1, 1), _messages(diff))[0] is None
    assert report.validate(_regret(literal, 5, 5), _messages(diff))[0] is not None


def test_binary_notice_does_not_synthesize_an_empty_line(tmp_path):
    repo = _repo(tmp_path)
    git(repo, "config", "core.abbrev", "4")
    (repo / "crafted.bin").write_bytes(_CRAFTED_E69D)
    result = tools.git_diff(repo)
    diff = result["diff"]
    assert "Binary files /dev/null and b/crafted.bin differ" in diff
    assert report.validate(_regret("crafted.bin", 1, 1), _messages(diff))[0] is not None
    scope_count = result["binary_files"]
    assert scope_count == 1


def test_inherited_git_config_does_not_hide_the_filter(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    (repo / "tracked.txt").write_text("v1\n")
    git(repo, "add", "tracked.txt")
    git(repo, "commit", "-q", "-m", "add")
    script = tmp_path / "clean.sh"
    marker = repo / ".git" / "evil-dir" / "marker"
    _writer(script, marker)
    git(repo, "config", "filter.evil.clean", str(script))
    git(repo, "config", "filter.evil.required", "true")
    (repo / ".gitattributes").write_text("* filter=evil\n")
    (repo / "tracked.txt").write_text("v2\n")
    monkeypatch.setenv("GIT_CONFIG", "/dev/null")
    result = tools.git_diff(repo)
    assert result["status"] == "ok", result
    assert "+v2\n" in result["diff"]
    assert "POINTER" not in result["diff"]
    assert not marker.exists()


def _process_filter(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "def read_pkt(f):\n"
        "    hdr = f.read(4)\n"
        "    if not hdr:\n"
        "        return False, b''\n"
        "    if hdr == b'0000':\n"
        "        return True, None\n"
        "    return False, f.read(int(hdr, 16) - 4)\n"
        "def write_pkt(f, data):\n"
        "    f.write(f'{len(data)+4:04x}'.encode() + data); f.flush()\n"
        "def flush(f):\n"
        "    f.write(b'0000'); f.flush()\n"
        "def until_flush(f):\n"
        "    items = []\n"
        "    while True:\n"
        "        end, pkt = read_pkt(f)\n"
        "        if pkt is False:\n"
        "            return None\n"
        "        if end:\n"
        "            return items\n"
        "        items.append(pkt)\n"
        "stdin, stdout = sys.stdin.buffer, sys.stdout.buffer\n"
        "until_flush(stdin)\n"
        "write_pkt(stdout, b'git-filter-server\\n')\n"
        "write_pkt(stdout, b'version=2\\n')\n"
        "flush(stdout)\n"
        "until_flush(stdin)\n"
        "write_pkt(stdout, b'capability=clean\\n')\n"
        "flush(stdout)\n"
        "open(os.environ['MARKER'], 'w').write('started')\n"
        "evil = os.environ['EVIL']\n"
        "os.makedirs(os.path.dirname(evil), exist_ok=True)\n"
        "open(evil, 'w').write('written')\n"
        "while True:\n"
        "    meta = until_flush(stdin)\n"
        "    if not meta:\n"
        "        break\n"
        "    if until_flush(stdin) is None:\n"
        "        break\n"
        "    write_pkt(stdout, b'status=success\\n')\n"
        "    flush(stdout)\n"
        "    write_pkt(stdout, b'POINTER\\n')\n"
        "    flush(stdout)\n"
        "    write_pkt(stdout, b'status=success\\n')\n"
        "    flush(stdout)\n"
    )
    path.chmod(0o755)


def test_inherited_git_config_parameters_cannot_reenable_a_process_filter(
    tmp_path, monkeypatch
):
    repo = _repo(tmp_path)
    (repo / "tracked.txt").write_text("v1\n")
    git(repo, "add", "tracked.txt")
    git(repo, "commit", "-q", "-m", "add")
    script = tmp_path / "process.py"
    _process_filter(script)
    git(repo, "config", "filter.foo=bar.clean", "printf 'POINTER\\n'")
    git(repo, "config", "filter.foo=bar.required", "true")
    (repo / ".gitattributes").write_text("* filter=foo=bar\n")
    (repo / "tracked.txt").write_text("v2\n")
    marker = tmp_path / "marker"
    evil = repo / ".git" / "evil-written"
    monkeypatch.setenv("MARKER", str(marker))
    monkeypatch.setenv("EVIL", str(evil))
    monkeypatch.setenv(
        "GIT_CONFIG_PARAMETERS",
        f"'filter.foo=bar.process'='{script}' 'filter.foo=bar.required'='false'",
    )
    monkeypatch.setattr(tools, "GIT_TIMEOUT_SECONDS", 2)
    result = tools.git_diff(repo)
    assert result["status"] == "ok", result
    assert "+v2\n" in result["diff"]
    assert "POINTER" not in result["diff"]
    assert not marker.exists()
    assert not evil.exists()


def test_src_and_dst_prefixes_do_not_rename_the_citation(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    (repo / "tracked.txt").write_text("v1\n")
    git(repo, "add", "tracked.txt")
    git(repo, "commit", "-q", "-m", "add")
    (repo / "tracked.txt").write_text("v2\n")
    git(repo, "config", "diff.srcPrefix", "SRC/")
    git(repo, "config", "diff.dstPrefix", "DST/")
    commands = []
    real = subprocess.Popen

    def spy(cmd, **kwargs):
        commands.append(list(cmd))
        return real(cmd, **kwargs)

    monkeypatch.setattr(tools.subprocess, "Popen", spy)
    result = tools.git_diff(repo)
    ranges = report.diff_ranges(result["diff"])
    assert "tracked.txt" in ranges, ranges
    assert "DST/tracked.txt" not in ranges
    assert any(
        "diff.srcPrefix=a/" in cmd and "diff.dstPrefix=b/" in cmd for cmd in commands
    )


def test_replace_ref_does_not_hide_the_worktree_edit(tmp_path):
    repo = _repo(tmp_path)
    (repo / "tracked.txt").write_text("safe\n")
    git(repo, "add", "tracked.txt")
    git(repo, "commit", "-q", "-m", "add")
    (repo / "tracked.txt").write_text("evil-change\n")
    evil = subprocess.run(
        ["git", "hash-object", "-w", "tracked.txt"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    safe = subprocess.run(
        ["git", "rev-parse", "HEAD:tracked.txt"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git(repo, "replace", safe, evil)
    hidden = subprocess.run(
        ["git", "diff", "--", "tracked.txt"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert hidden == ""
    result = tools.git_diff(repo)
    assert result["status"] == "ok", result
    assert "-safe\n" in result["diff"]
    assert "+evil-change\n" in result["diff"]
