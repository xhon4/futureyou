"""Round-5 review regression. The CLI test failed on b68e9f1."""

import os

from conftest import git
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from futureyou import agent, cli, report


def _citing_model(raw_key: str) -> GenericFakeChatModel:
    finding = report.Finding(
        type="Potential regret",
        title="byte name",
        why="the path is not utf-8",
        suggestion="rename it",
        change_path=raw_key,
        change_start=5,
        change_end=5,
    )

    class Citing(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(lambda messages: report.Report(findings=[finding]))

    return Citing(messages=iter([AIMessage("reviewed")]))


def test_cli_review_prints_a_non_utf8_filename(monkeypatch, tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "README.md").write_text("base\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-q", "-m", "base")
    raw = b"caf" + bytes([0xE9]) + b".py"
    raw_key = os.fsdecode(raw)
    fd = os.open(repo / raw_key, os.O_CREAT | os.O_WRONLY, 0o644)
    os.write(fd, b"1\n2\n3\n4\n5\n")
    os.close(fd)
    git(repo, "add", "--", raw_key)
    git(repo, "commit", "-q", "-m", "add")
    fd = os.open(repo / raw_key, os.O_WRONLY | os.O_TRUNC, 0o644)
    os.write(fd, b"1\n2\n3\n4\nfive\n")
    os.close(fd)

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(agent, "load_model", lambda: _citing_model(raw_key))

    assert cli.main(["review", str(repo), "--thread", "bytes"]) == 0
    out, err = capsys.readouterr()
    out.encode("utf-8")
    err.encode("utf-8")
    assert err == ""
    assert "model call failed" not in err
    assert "\\udce9" in out
    assert "Potential regret" in out
