"""Run the director on one repository with one task, then report.

    director-bench run --repo REPO --prompt-file TASK.md --out OUT --sdk SDK \
        --model anthropic/claude-sonnet-4-5 --api-key-env ANTHROPIC_API_KEY

It starts a director server of its own, opens an org on ``REPO`` with the task,
answers what waits on the human, and ends when the session's work was accepted
and landed in ``REPO`` (or on a timeout). ``OUT`` then holds:

    result.json         how it ended, what it cost, what waited on the human
    team_usage.json     whether and how the org used its teams
    session_trace.jsonl the session each time it changed
    driver.log          this driver's own account
    server.log          the director server's output
    state/              the server's whole state: every agent's events

``--resume`` runs a further session of the same org on the same state.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from director_bench.budget import Ledger, run_cost
from director_bench.server import Server, sdk_commit
from director_bench.team_usage import team_usage

CODE_TOOLS = ("terminal", "file_editor", "task_tracker")
# What the driver says for the human, who is not there.
ANSWERS = {
    "merge-waits": "Go on: merge it into the checkout.",
    "org-waits": "Go on.",
    "stalled": "Go on.",
}
# The session's cost limit was reached: nobody is there to raise it, so the run ends.
LIMIT_REACHED = "limit-reached"
NO_HUMAN = (
    "No human is available in this run. Decide it yourself in the way that "
    "best serves the task, note the decision in your report, and go on."
)
# The most times the driver answers one escalation before it calls the run blocked.
MOST_ANSWERS = 5


class Api:
    def __init__(self, url: str) -> None:
        self.url = url

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 120):
        request = urllib.request.Request(
            self.url + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            raw = error.read().decode(errors="replace")
            try:
                return error.code, json.loads(raw)
            except ValueError:
                return error.code, raw


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return done.stdout.strip()


def agent_request(args: argparse.Namespace) -> dict:
    """The ``agent`` of the conversation the org's first IC starts from."""
    if args.agent_json:
        return json.loads(Path(args.agent_json).read_text())
    llm: dict = {"model": args.model}
    if args.base_url:
        llm["base_url"] = args.base_url
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if key:
        llm["api_key"] = key
    if args.llm_json:
        llm.update(json.loads(args.llm_json))
    return {"llm": llm, "tools": [{"name": name} for name in CODE_TOOLS]}


class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo = Path(args.repo).resolve()
        self.out = Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.state = Path(args.state).resolve() if args.state else self.out / "state"
        self.sdk = Path(args.sdk).resolve()
        self.log_file = (self.out / "driver.log").open("a")
        self.price = (
            (args.price_in, args.price_out)
            if args.price_in is not None and args.price_out is not None
            else None
        )
        self.ledger = (
            Ledger(Path(args.budget_file).resolve(), args.budget_usd, str(self.out))
            if args.budget_file
            else None
        )
        self.cost = 0.0
        self.answered: list[dict] = []
        self.answers_of: dict[str, int] = {}
        self.stopped_by = ""

    def log(self, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def open_session(self, api: Api, task: str) -> dict:
        if self.args.resume:
            status, body = api.call("POST", "/api/director/org/sessions", {"text": task})
        else:
            settings = {
                name: value
                for name, value in (
                    ("max_depth", self.args.max_depth),
                    ("max_teams", self.args.max_teams),
                    ("session_cost_limit", self.args.cost_limit),
                )
                if value is not None
            }
            if settings:
                status, body = api.call("PATCH", "/api/director/settings", settings)
                if status != 200:
                    raise RuntimeError(f"Settings were refused ({status}): {body}")
                self.log(f"settings: {settings}")
            status, body = api.call(
                "POST",
                "/api/director/org",
                {
                    "title": self.args.title,
                    "task": task,
                    "at_workspace": True,
                    "conversation": {
                        "agent": agent_request(self.args),
                        "workspace": {"working_dir": str(self.repo)},
                        "autotitle": False,
                    },
                },
            )
        if status != 201:
            raise RuntimeError(f"The session was not opened ({status}): {body}")
        return body["session"]

    def answer_waiting(self, api: Api, session: dict) -> bool:
        """Answer what waits on the human. False once one escalation was
        answered so often that the run is stuck on it."""
        for team in session["teams"]:
            for escalation in team.get("escalations") or []:
                if escalation.get("held_by") is not None:
                    continue
                if escalation["id"] == LIMIT_REACHED:
                    self.log("the session's cost limit was reached")
                    self.stopped_by = "cost_limit"
                    return False
                key = f"{team['id']}/{escalation['id']}"
                self.answers_of[key] = self.answers_of.get(key, 0) + 1
                if self.answers_of[key] > MOST_ANSWERS:
                    self.log(f"gave up on escalation {key}")
                    return False
                answer = ANSWERS.get(escalation["id"], NO_HUMAN)
                status, body = api.call(
                    "POST",
                    f"/api/director/org/sessions/{session['id']}/teams/"
                    f"{team['team_id']}/escalations/{escalation['id']}/answer",
                    {"answer": answer},
                )
                self.answered.append(
                    {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "team": team["id"],
                        "id": escalation["id"],
                        "kind": escalation.get("kind"),
                        "raised_by": escalation.get("raised_by"),
                        "title": escalation.get("title"),
                        "detail": escalation.get("detail"),
                        "answer": answer,
                        "status": status,
                    }
                )
                self.log(f"answered escalation {key}: {escalation.get('title')!r} -> {status}")
        return True

    def over_budget(self, conversations: Path) -> str:
        """Count what the run has spent; name the limit it reached, if any."""
        self.cost = run_cost(conversations, self.price)
        if self.args.cost_limit is not None and self.cost >= self.args.cost_limit:
            self.log(f"this run spent ${self.cost:.2f}, its limit is ${self.args.cost_limit:.2f}")
            return "cost_limit"
        if self.ledger is not None:
            spent = self.ledger.record(self.cost)
            if spent >= self.ledger.cap:
                self.log(f"the budget is spent: ${spent:.2f} of ${self.ledger.cap:.2f}")
                return "budget"
        return ""

    def landed(self, session: dict, head_at_start: str) -> bool:
        """Whether the session's accepted work is in the repository's checkout."""
        if session.get("review") != "accepted" or session.get("status") == "working":
            return False
        if any(e["id"] == "merge-waits" for t in session["teams"] for e in t.get("escalations") or []):
            return False
        lead = next((t for t in session["teams"] if t.get("division_lead")), None)
        merge = (lead or {}).get("merge")
        if merge is not None:
            return bool(merge.get("code_landed"))
        return True

    def watch(
        self, api: Api, session_id: str, head_at_start: str, conversations: Path
    ) -> tuple[str, dict]:
        deadline = time.time() + self.args.timeout
        trace = (self.out / "session_trace.jsonl").open("a")
        seen = ""
        session: dict = {}
        outcome = "timeout"
        while time.time() < deadline:
            status, body = api.call("GET", f"/api/director/org/sessions/{session_id}")
            if status != 200:
                self.log(f"the session is gone ({status})")
                outcome = "lost"
                break
            session = body
            shown = json.dumps(session, sort_keys=True)
            if shown != seen:
                seen = shown
                trace.write(json.dumps({"at": time.time(), "session": session}) + "\n")
                trace.flush()
                places = ", ".join(
                    f"{t['id']}:{t.get('status')}"
                    + (f"/{t['review']['state']}" if t.get("review") else "")
                    for t in session["teams"]
                    if t.get("agents")
                )
                self.log(f"session {session.get('status')} review={session.get('review')} [{places}]")
            if self.landed(session, head_at_start):
                outcome = "landed"
                break
            if not self.answer_waiting(api, session):
                outcome = self.stopped_by or "blocked"
                break
            outcome = self.over_budget(conversations)
            if outcome:
                break
            outcome = "timeout"
            time.sleep(self.args.poll)
        trace.close()
        return outcome, session

    def run(self) -> int:
        task = Path(self.args.prompt_file).read_text()
        head_at_start = git(self.repo, "rev-parse", "HEAD")
        started = time.time()
        server = Server(
            self.sdk, self.state, self.repo, self.out / "server.log",
            self.args.max_concurrent_runs,
        )
        if self.ledger is not None and self.ledger.spent() >= self.ledger.cap:
            self.log(f"not started: the budget of ${self.ledger.cap:.2f} is already spent")
            (self.out / "result.json").write_text(
                json.dumps({"outcome": "budget", "landed": False, "error": "budget spent before start"}, indent=2) + "\n"
            )
            return 3
        self.log(f"repo {self.repo} at {head_at_start[:12]}; sdk {sdk_commit(self.sdk)[:12]}")
        server.start()
        self.log(f"director server on {server.url}")
        api = Api(server.url)
        outcome, session, error = "error", {}, ""
        try:
            session = self.open_session(api, task)
            self.log(f"session {session['id']} opened")
            outcome, session = self.watch(api, session["id"], head_at_start, server.conversations)
            if outcome in ("budget", "cost_limit"):
                # At once: every further model call is money over the limit.
                server.stop()
                api = None
            usage = team_usage(api, session, server.conversations, self.price)
        except Exception as problem:  # noqa: BLE001 - the run must still report
            error = f"{type(problem).__name__}: {problem}"
            self.log(f"failed: {error}")
            usage = team_usage(None, session, server.conversations, self.price) if session else {}
        finally:
            server.stop()
        self.cost = run_cost(server.conversations, self.price)
        if self.ledger is not None:
            self.ledger.record(self.cost)
        head = git(self.repo, "rev-parse", "HEAD")
        result = {
            "outcome": outcome,
            "error": error,
            "landed": outcome == "landed",
            "repo": str(self.repo),
            "head_at_start": head_at_start,
            "head_at_end": head,
            "sdk_commit": sdk_commit(self.sdk),
            "model": self.args.model,
            "max_depth": self.args.max_depth,
            "resumed": bool(self.args.resume),
            "wall_seconds": round(time.time() - started, 1),
            "session_id": session.get("id"),
            "session_status": session.get("status"),
            "session_review": session.get("review"),
            "usage": usage.get("usage"),
            "cost": round(self.cost, 6),
            "budget": (
                {"file": str(self.ledger.path), "cap": self.ledger.cap, "spent": self.ledger.spent()}
                if self.ledger is not None
                else None
            ),
            "used_teams": usage.get("used_teams"),
            "escalations_answered_for_the_human": self.answered,
        }
        (self.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        (self.out / "team_usage.json").write_text(json.dumps(usage, indent=2) + "\n")
        self.log(
            f"{outcome}: head {head_at_start[:12]} -> {head[:12]}, "
            f"used_teams={usage.get('used_teams')}, {result['wall_seconds']}s"
        )
        return {"landed": 0, "budget": 3, "cost_limit": 3}.get(outcome, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="director-bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the director on one repository and task")
    run.add_argument("--repo", required=True, help="git repository to work in; its checkout receives the result")
    run.add_argument("--prompt-file", required=True, help="file with the task")
    run.add_argument("--out", required=True, help="directory for the report and the kept state")
    run.add_argument("--sdk", default=os.environ.get("DIRECTOR_SDK"), help="software-director-sdk checkout (or $DIRECTOR_SDK)")
    run.add_argument("--state", help="server state directory (default OUT/state)")
    run.add_argument("--title", default="Bench", help="name of the org's top team")
    run.add_argument("--model", default=os.environ.get("DIRECTOR_MODEL"), help="LiteLLM model name (or $DIRECTOR_MODEL)")
    run.add_argument("--base-url", default=os.environ.get("DIRECTOR_BASE_URL"))
    run.add_argument("--api-key-env", default="DIRECTOR_API_KEY", help="name of the variable that holds the API key")
    run.add_argument("--llm-json", help="further LLM fields as JSON, e.g. '{\"reasoning_effort\": \"high\"}'")
    run.add_argument("--agent-json", help="file with a whole agent to use instead (e.g. an ACPAgent)")
    run.add_argument("--max-depth", type=int, help="most levels of teams; 1 forbids sub-teams")
    run.add_argument("--max-teams", type=int)
    run.add_argument("--cost-limit", type=float, help="dollars this run may spend; reaching it ends the run")
    run.add_argument("--budget-file", help="ledger shared by runs; with --budget-usd, no run goes on once their total reaches it")
    run.add_argument("--budget-usd", type=float, help="the cap of the ledger in dollars")
    run.add_argument("--price-in", type=float, help="dollars per million input tokens, for a model with no known price")
    run.add_argument("--price-out", type=float, help="dollars per million output tokens")
    run.add_argument("--max-concurrent-runs", type=int, default=10, help="agents that may run at once")
    run.add_argument("--timeout", type=float, default=3600, help="seconds until the run is given up")
    run.add_argument("--poll", type=float, default=2.0, help="seconds between looks at the session")
    run.add_argument("--resume", action="store_true", help="open a further session on the same state")
    args = parser.parse_args(argv)
    if not args.sdk:
        parser.error("--sdk or $DIRECTOR_SDK is required")
    if not args.model and not args.agent_json:
        parser.error("--model, $DIRECTOR_MODEL or --agent-json is required")
    if bool(args.budget_file) != (args.budget_usd is not None):
        parser.error("--budget-file and --budget-usd go together")
    return Run(args).run()


if __name__ == "__main__":
    sys.exit(main())
