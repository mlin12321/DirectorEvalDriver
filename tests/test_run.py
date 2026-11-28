"""The driver against a real director server and a scripted model: no tokens.

Needs a software-director-sdk checkout with its environment synced, at
``$DIRECTOR_SDK`` or two folders up, beside ``benchmarks/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import stub_llm  # noqa: E402

from director_eval_driver.run import main  # noqa: E402

SDK = Path(os.environ.get("DIRECTOR_SDK") or Path(__file__).parents[3] / "software-director-sdk")
pytestmark = pytest.mark.skipif(
    not (SDK / ".venv" / "bin" / "agent-server").exists(),
    reason=f"no synced director SDK at {SDK}",
)


def new_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    return repo


def drive(tmp_path: Path, mode: str, *more: str, command: str = "run") -> tuple[int, dict, dict, Path]:
    repo = tmp_path / "repo"
    if not repo.exists():
        new_repo(tmp_path)
    task = tmp_path / "task.md"
    task.write_text("Add the files.\n")
    model = stub_llm.serve(mode, log=tmp_path / "stub.jsonl")
    out = tmp_path / "out"
    os.environ["DIRECTOR_API_KEY"] = "stub"
    try:
        code = main(
            [command, "--repo", str(repo), "--prompt-file", str(task), "--out", str(out),
             "--sdk", str(SDK), "--model", "openai/stub",
             "--base-url", f"http://127.0.0.1:{model.server_address[1]}/v1",
             "--timeout", "90", "--poll", "0.3", *more]
        )
    finally:
        model.shutdown()
    result = json.loads((out / "result.json").read_text())
    usage = json.loads((out / "team_usage.json").read_text()) if (out / "team_usage.json").exists() else {}
    return code, result, usage, repo


def files(repo: Path) -> set[str]:
    listed = subprocess.run(
        ["git", "-C", str(repo), "ls-files"], capture_output=True, text=True, check=True
    )
    return set(listed.stdout.split())


def test_a_solo_run_lands_and_reports_no_teams(tmp_path: Path) -> None:
    code, result, usage, repo = drive(tmp_path, "solo")

    assert (code, result["outcome"]) == (0, "landed")
    assert "solo/solo.md" in files(repo)
    assert usage["used_teams"] is False
    assert usage["summary"]["sub_teams_started"] == 0
    assert usage["tool_calls"]["submit_review"] == 1
    # The work is still reviewed by a second agent before it lands.
    assert usage["summary"]["reviews_given"] == 1
    # The run's worktrees stay under its own state, whatever the shell sets.
    assert (tmp_path / "out" / "state" / "worktrees").is_dir()


def test_a_run_that_splits_reports_its_teams(tmp_path: Path) -> None:
    code, result, usage, repo = drive(tmp_path, "split")

    assert (code, result["outcome"]) == (0, "landed")
    assert {"pkg_alpha/alpha.md", "pkg_beta/beta.md"} <= files(repo)
    assert usage["used_teams"] is True
    summary = usage["summary"]
    assert (summary["proposals"], summary["approvals"]) == (1, 1)
    assert (summary["sub_teams_started"], summary["tasks_given_to_teams"]) == (2, 2)
    assert summary["deepest_level"] == 1
    assert usage["tool_calls_by_role"]["session-manager"] == {"approve_teams": 1}
    assert usage["tool_calls_by_role"]["sub-team-ic"]["submit_review"] == 2


def test_a_run_ends_when_the_shared_budget_is_spent(tmp_path: Path) -> None:
    ledger = tmp_path / "budget.json"
    # Every scripted call costs dollars at this price, so the first poll is over.
    code, result, _, repo = drive(
        tmp_path, "split", "--budget-file", str(ledger), "--budget-usd", "1",
        "--price-in", "100000", "--price-out", "100000",
    )

    assert (code, result["outcome"], result["landed"]) == (3, "budget", False)
    assert json.loads(ledger.read_text())["spent"] >= 1

    # A further run on the same ledger does not start a server at all.
    other = tmp_path / "second"
    other.mkdir()
    code, result, _, _ = drive(other, "solo", "--budget-file", str(ledger), "--budget-usd", "1")
    assert (code, result["outcome"]) == (3, "budget")
    assert not (other / "out" / "state").exists()


def test_a_queue_is_worked_session_by_session_and_submitted_by_tag(tmp_path: Path) -> None:
    import threading
    import time

    repo = new_repo(tmp_path)
    queue = tmp_path / "TASK_QUEUE.md"
    queue.write_text("# Tasks\n- M1: See SRS at /srs/M1_SRS.md\n- M2: See SRS at /srs/M2_SRS.md\n")

    def tags() -> set[str]:
        listed = subprocess.run(["git", "-C", str(repo), "tag"], capture_output=True, text=True)
        return set(listed.stdout.split())

    def unlock_a_third() -> None:
        # As the benchmark does: a submission makes a further task available.
        while "agent-impl-M1" not in tags():
            time.sleep(0.2)
        queue.write_text("# Tasks\n- M3: See SRS at /srs/M3_SRS.md\n")

    threading.Thread(target=unlock_a_third, daemon=True).start()
    code, result, usage, _ = drive(
        tmp_path, "solo", "--queue", str(queue), "--queue-idle", "4", "--split-hint",
        command="queue"
    )

    assert (code, result["outcome"]) == (0, "done")
    assert tags() == {"agent-impl-M1", "agent-impl-M2", "agent-impl-M3"}
    assert [one["tasks"] for one in result["sessions"]] == [["M1", "M2"], ["M3"]]
    # The hint to split went with the two tasks, not with the one that came alone.
    asked = [json.loads(line) for line in (tmp_path / "stub.jsonl").read_text().splitlines()]
    hinted = {name for name in ("M1", "M3") for one in asked
              if "propose one sub-team per part" in json.dumps(one) and f"- {name}: requirements" in json.dumps(one)}
    assert hinted == {"M1"}
    assert result["split_hint"] is True
    # The second session ran in the same org, and its agents are counted too.
    assert usage["tool_calls"]["submit_review"] == 2
    assert "unseated" not in usage["tool_calls_by_role"]


def test_each_task_is_submitted_as_the_start_plus_its_own_commits(tmp_path: Path) -> None:
    from director_eval_driver.run import git, task_commits

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")

    def commit(file: str, text: str, message: str) -> None:
        (repo / file).write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", message)

    commit("base.txt", "base\n", "start")
    base = git(repo, "rev-parse", "HEAD")
    commit("one.txt", "1\n", "first\n\nTask: M1")
    commit("two.txt", "2\n", "second\n\nTask: M2.1")
    commit("all.txt", "all\n", "for every task\n\nTask: shared")
    commit("one.txt", "1\n1b\n", "first, again\n\nTask: M1")
    # Changes the second task's file: cannot be applied without that task.
    commit("two.txt", "2\n3\n", "third, on top of the second\n\nTask: M3")

    found = task_commits(repo, base, ["M1", "M2.1", "M3", "M4"])
    assert set(found) == {"M1", "M2.1"}  # M3 does not apply alone, M4 has no commit

    def files(commit: str) -> set[str]:
        return set(git(repo, "ls-tree", "--name-only", commit).split())

    assert files(found["M1"]["commit"]) == {"base.txt", "one.txt", "all.txt"}
    assert git(repo, "show", f"{found['M1']['commit']}:one.txt") == "1\n1b"
    assert files(found["M2.1"]["commit"]) == {"base.txt", "two.txt", "all.txt"}
    assert found["M1"]["own_commits"] == 2 and found["M1"]["shared_commits"] == 1
    assert git(repo, "status", "--porcelain") == "" and git(repo, "worktree", "list").count("\n") == 0


def test_agents_think_as_much_as_claude_code_does_unless_told_otherwise() -> None:
    from argparse import Namespace

    from director_eval_driver.run import agent_request

    args = Namespace(agent_json=None, model="anthropic/m", base_url=None,
                     api_key_env=None, llm_json=None, no_web=False, command_wait=300, context_tokens=0)
    assert agent_request(args)["llm"]["reasoning_effort"] == "medium"
    assert agent_request(args)["tools"][0] == {"name": "terminal", "params": {"max_observation_wait_seconds": 300}}
    assert "condenser" not in agent_request(args)
    args.context_tokens = 150000
    assert agent_request(args)["condenser"]["max_tokens"] == 150000
    args.llm_json = '{"reasoning_effort": "high"}'
    assert agent_request(args)["llm"]["reasoning_effort"] == "high"
