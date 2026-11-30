"""Run the director on one repository with one task, then report.

    director-eval run --repo REPO --prompt-file TASK.md --out OUT --sdk SDK \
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

    director-eval queue --queue /e2e_workspace/TASK_QUEUE.md --repo /testbed ...

works through a queue of tasks that grows while it runs (SWE-Milestone): each
session takes the tasks that are listed and not yet submitted, and when its
work landed the driver submits them by tagging the checkout. The org and what
it learned stay from one session to the next.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from director_eval_driver.budget import Ledger, run_cost
from director_eval_driver.server import Server, sdk_commit
from director_eval_driver.team_usage import team_usage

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
NO_EVENT_LIMIT = 1_000_000
# Said to an IC whose turn ended with the work neither submitted nor blocked:
# with a human at the screen, the human would say it.
NUDGE = (
    "[no human is watching this run] Your turn ended, but the work is not "
    "submitted and nothing is escalated, so nothing will wake you. Helpers "
    "your own tool started in the background do not wake you either: do not "
    "wait for them. Go on with the task now, and call `submit_review` when it "
    "is done."
)
# Said to an IC that stopped after its work was sent back.
SENT_BACK = (
    "[no human is watching this run] Your work was sent back and your turn "
    "ended without a new submission, so nothing will wake you. Nobody can "
    "accept it in your place. Take up what the review named: do it, or give "
    "it to sub-teams where it is more than you can do, then call "
    "`submit_review`."
)
# Said to every IC when the run's time is nearly up (`--grace`).
CLOSING = (
    "[no human is watching this run] The run ends in {minutes} minutes. Start "
    "nothing new. Finish or undo the change you are in the middle of, so that "
    "what you have builds and runs, and commit it: only committed work is "
    "kept. {role}"
)
CLOSING_LEAD = (
    "As the lead, also review what your sub-teams have submitted, accept what "
    "builds with the whole, and leave the whole committed in a state that "
    "builds and runs."
)
CLOSING_TEAM = "If it meets your task, submit it for review at once."
# `--sub-agents`: said to every agent that has the `task` tool.
SUB_AGENTS_ADVICE = """<SUB_AGENTS>
You have the `task` tool, which starts an agent that does one piece of work
for you and reports back.
- Finding out what is asked for is leg-work that splits: where its parts do
  not depend on each other, start one agent for each part in a single reply,
  so that they work side by side.
- Tell each all it needs, since it knows nothing of your work: the full paths
  of the files it uses, what to find out, and what to report (the cases and
  the exact results it saw).
- Write what they report into the spec, and into the contracts where
  sub-teams need it: only what is written down is kept and handed on.
- Building a part that someone should own is a sub-team's work, not theirs.
</SUB_AGENTS>"""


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


# What Claude Code runs a model at when nothing is set (its traces say
# `"effort": "medium"`). The SDK's own default is "high", which made the
# director's agents think about six times as much as the baseline they are
# compared with.
REASONING_EFFORT = "medium"


def agent_request(args: argparse.Namespace, where: str = "") -> dict:
    """The ``agent`` of the conversation the org's first IC starts from.
    ``where`` is told to every agent of the run after its instructions."""
    if args.agent_json:
        agent = json.loads(Path(args.agent_json).read_text())
        if args.no_web and agent.get("acp_command"):
            # Its web tools run on its provider's side: refuse them at the door.
            relay = Path(__file__).with_name("acp_no_web.py")
            agent["acp_command"] = [sys.executable, str(relay), *agent["acp_command"]]
        return agent
    llm: dict = {"model": args.model, "reasoning_effort": REASONING_EFFORT}
    if args.base_url:
        llm["base_url"] = args.base_url
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if key:
        llm["api_key"] = key
    if args.llm_json:
        llm.update(json.loads(args.llm_json))
    tools: list[dict] = [{"name": name} for name in CODE_TOOLS]
    if args.command_wait:
        # Left alone the terminal waits as long as a command keeps printing,
        # so one that prints without end holds its agent for the whole run.
        tools[0]["params"] = {"max_observation_wait_seconds": args.command_wait}
    if args.sub_agents:
        tools.append({"name": "task_tool_set"})
    agent: dict = {"llm": llm, "tools": tools}
    told = [where] if where else []
    if args.sub_agents:
        told.append(SUB_AGENTS_ADVICE)
    if args.split_hint:
        told.append(split_advice(args.split_when))
    if told:
        agent["agent_context"] = {"system_message_suffix": "\n\n".join(told)}
    if args.context_tokens:
        # Left alone an agent's history only grows, and every call pays for
        # all of it: one long task read 32 million tokens in 120 calls.
        agent["condenser"] = {
            # Counted as the provider counts: the count made on this machine
            # was about half of it, and let histories grow to twice the limit.
            "kind": "ReportedTokensCondenser",
            "llm": {**llm, "usage_id": "condenser"},
            "max_tokens": args.context_tokens,
            # The condenser also cuts a history of more than 240 events,
            # whatever their size: agents here take several hundred steps and
            # lost half of what they knew every 120 of them. Tokens alone
            # decide.
            "max_size": NO_EVENT_LIMIT,
        }
    return agent


NO_WEB = """Rule for every agent that works on this, and for every sub-team (repeat it in
each task you give one): work from this repository alone. Do not search the web,
and do not fetch or open anything from outside this machine: not the project's
own repository, its issues, pull requests or later versions, nor any copy of
them. Installing the dependencies the repository already names is allowed.

"""

# Told to every agent of a run: the director gives each team its own checkout,
# which a task written for one working directory does not know of.
WHERE_YOU_WORK = """<WHERE_YOU_WORK>
A note from the system that runs this task; it is not part of the task.
- You work in your own checkout of the repository: the directory your shell
  starts in. Where the task speaks of the repository, the workspace or its
  root, that checkout is meant.
- Only what is committed in your checkout is collected. Work done anywhere
  else on this machine is lost, in `{repo}` too: do not work there.
{given}</WHERE_YOU_WORK>
"""
GIVEN_FILES = """- Files that came with the task but are not in git are not in your checkout.
  They are where they came, in `{kept}`:
{files}
  Use them there and leave them as they are: that is all you do in that
  directory. What the task asks you to produce under such a path goes in your
  checkout.
"""


# What `--split-hint` tells every agent of the run, at whatever level its team
# is: it goes with the agent itself, since a sub-team is told nothing of what
# the team above was asked. Left alone no team ever split; told only at the
# top, the lead split once and one sub-team was left with most of the work.
# Told that unsplit work is incomplete, a lead handed in a stub within a
# minute, called it too small to split and held to that through six reviews:
# so the advice asks for a survey first and leaves the choice to the team.
SPLIT_ADVICE_FORM = """<WORKING_IN_TEAMS>
This run measures how teams of agents do. What follows holds for every team,
the first one and each sub-team alike.

Survey before you build
- Find out how large the work is before you write code: go through
  everything that is asked (every option, every kind of input, every error
  case of a reference; every requirement of a task list) and write the areas
  of behaviour you find into the spec, each with a rough size.
- The work is done when all of that behaviour is there. A small version that
  runs is a start, not something to hand in.
- Size the work from the survey, never from the code you would write first.
- The survey is done once, by the team that splits. A sub-team starts from
  what it was given (its task, the contracts, the spec above) and looks only
  into what they leave open; its first commit is code, not a second survey.

{whether}How to split
- By architecture: each sub-team owns a folder and one concern. As many
  sub-teams as the architecture has parts. Lay the code out so that it has
  such parts.
- Where the work is a list of tasks, find the parts from the folders each task
  touches, and give every sub-team its tasks with the files that hold their
  requirements.
- Compare the parts' sizes. Where one part is most of the work, say so in its
  instruction, so that its team can split it again.

Decide in the documents, before you propose
- Contracts: each interface with its exact signatures and worked examples
  taken from the behaviour asked for: the input, the exact output with its
  trailing whitespace and newlines, the exit code, the error text. Say for
  each boundary which side adds what.
- Spec: the parts, their relative size, and the order they come together in.
- Everything the survey found goes into these documents and into each team's
  task: for each area the cases, the exact results you saw, the pitfalls. A
  sub-team should be able to build its area from them without asking the
  reference again what you already asked it.

{first}While you work
- Test through the real entry point.
- Commit after each step that works, and only what builds and runs: only
  what is committed can be reviewed, merged or kept when a run ends early.
- A sub-team submits each piece that works for review; do not hold work back
  for a larger one. Work joins the whole only by being accepted.
- Keep your test and comparison scripts in your folder, not in /tmp.

Bring the parts together as they arrive
- Accept only work with which the whole still builds and runs; send back
  what breaks it. After each piece of work you accept, build and run the
  whole and check the joins against the examples in the contracts.
- Give a team its next task as soon as you accepted its work; do not wait
  for the last team, and do not wait idle: there is work of your own.
- Once a sub-team has a folder, the code in it is that team's. Ask the team
  for a change there; do not write it yourself.

When you review
- Judge the work against what was asked. Send it back for behaviour that is
  missing or wrong, and name the areas; where they are many, say which could
  go to sub-teams. Do not send it back for the lack of a split alone.
</WORKING_IN_TEAMS>"""

# `--split-when`: `free` leaves the choice to the team (no team split under it,
# each agent built everything alone); `early` asks for the choice right after
# the survey, before anything is built.
WHETHER_TO_SPLIT = {
    "free": """Whether to split
- Splitting is a means, not a rule: nobody sends work back only because it
  was not split. What counts is how much of what was asked is there and right.
- One agent has one context and works on one thing at a time. Sub-teams work
  at the same time, each with a fresh context on its own part. Where the
  survey shows several areas that are each a real job, that is what sub-teams
  are for: you keep the contracts, the skeleton and the joining.
- Work that is one concern, or small, you do yourself. Say so in the spec.
- You may split later too: when the list of what is still missing is long,
  or you find the work larger than you took it for, give the missing areas to
  sub-teams on top of what exists, instead of handing in less.
- A sub-team judges its part the same way: a part that is large has an
  architecture of its own.

""",
    "always": None,
    "core": """Whether to split
- Build a small whole that works yourself, before anything is split: it runs
  through its real entry point and does the commonest things asked, however
  plainly. You learn the work by building it, and every part gets code that
  runs to start from.
- Give it real effort: a good part of the whole work is yours here. Build it
  the way the finished work will be built, not as a stand-in to be thrown
  away, and check it against what is asked on the commonest cases before you
  go on.
- Give each area that will be split its place in it now: the whole already
  calls each area where its work will go, through what the contracts name. A
  sub-team's work then takes effect when it lands, with nothing left to wire.
- Then go through what is asked again and write into the spec what is still
  missing, as areas with a rough size. Where several of them are each a real
  job, split now: sub-teams take the missing areas on top of what runs, and
  you keep the common parts, the contracts and the joining.
- Do not go on alone past that point: one agent has one context and works on
  one thing at a time, while sub-teams work at the same time, each with a
  fresh context on its own area.
- What is left that is one concern, or small, you do yourself. Say so in the
  spec.
- A sub-team judges its part the same way: a part that is large has an
  architecture of its own.

""",
    "tandem": """Whether to split
- Split straight after the survey; do not build the work first. What the
  sub-teams need from you to start is in the documents and the skeleton, not
  in finished code.
- Put the promises in the contracts: for each area its interface, with exact
  signatures and worked examples; for each part that more than one area uses,
  its name, where it is, and that it is yours.
- Then work in tandem with the sub-teams. They build their areas; you build
  the common parts, the ones they wait on first. Commit each piece as soon as
  it works and tell the teams that use it, so that nobody waits for all of it.
- Each sub-team answers for its area from end to end: the behaviour, its
  checks through the one shared way of checking, and that it keeps the
  contracts. A team that needs something of a common part that is not there
  yet builds against the contract and says what it needs; it does not write
  its own.
- What is one concern, or small, you do yourself. Say so in the spec.
- A sub-team judges its part the same way: a part that is large has an
  architecture of its own.

""",
    "slices": """Whether to split
- Split straight after the survey; do not build the work first, and do not
  keep a core for yourself. The first working whole is built by the
  sub-teams, each from its own area.
- Put the promises in the contracts: for each area its interface, with exact
  signatures and worked examples. Each part that more than one area uses
  belongs to one sub-team, named in the contracts as its owner; the others
  use it and ask that team for what it lacks.
- Give each sub-team as its first task the thinnest slice of its area that the
  commonest cases need. Join the slices as they arrive: that is the first
  whole that works. Then give each team the depth of its area, by where the
  whole falls shortest.
- Each sub-team answers for its area from end to end: the behaviour, its
  checks through the one shared way of checking, and that it keeps the
  contracts.
- You write no area's code. Your work is the contracts, the skeleton, the
  joining after each accept, and checking the whole against what is asked.
- What is one concern, or small, you do yourself. Say so in the spec.
- A sub-team judges its part the same way: a part that is large has an
  architecture of its own.

""",
    "early": """Whether to split
- Decide it from the survey, before you build. Where the spec lists several
  areas that are each a real job, split now: write the contracts, commit the
  skeleton, propose the sub-teams, and let them build the areas. An agent that
  builds everything first and splits afterwards leaves its sub-teams only
  polish, and has spent the run alone.
- One agent has one context and works on one thing at a time. Sub-teams work
  at the same time, each with a fresh context on its own part. You keep the
  contracts, the skeleton and the joining.
- Work that is one concern, or small, you do yourself. Say so in the spec.
- You may split later too: when the list of what is still missing is long,
  give the missing areas to sub-teams on top of what exists, instead of
  handing in less.
- A sub-team judges its part the same way: a part that is large has an
  architecture of its own.

""",
}


# What a team commits before its sub-teams start: stubs that keep the
# contracts, or under `core` the small whole it built.
BEFORE_SUB_TEAMS = {
    "skeleton": """A running skeleton first
- Before the sub-teams start, commit stubs that keep the contracts, so that
  the whole builds and runs through its real entry point. Teams build on that
  and do not write private stubs of each other.

""",
    "core": """What runs comes first
- The sub-teams start from the small whole you built and committed: lay it
  out so that each area has its folder, and say in the contracts what of it
  is common and stays yours. Teams build on that and do not write private
  copies of each other's parts.

""",
}


def split_advice(when: str) -> str:
    return SPLIT_ADVICE_FORM.replace(
        "{whether}", WHETHER_TO_SPLIT["early" if when == "always" else when]
    ).replace("{first}", BEFORE_SUB_TEAMS["core" if when == "core" else "skeleton"])


# The task itself only points at it. Under `always` the task also says that it
# is one for sub-teams: under `free` and `early` no lead split before it had
# built everything, so whether teams help could not be seen at all.
SPLIT_HINT = (
    "How to organise this work: follow <WORKING_IN_TEAMS> in your instructions.\n\n"
)
SPLIT_ALWAYS = (
    "How to organise this work: it is given to you to be built by sub-teams. "
    "Follow <WORKING_IN_TEAMS> in your instructions: survey what is asked, "
    "write the spec and the contracts, commit the running skeleton, then "
    "propose sub-teams by architecture and give them the areas. Do this "
    "first; do not build the areas yourself. Your own work is the skeleton, "
    "the joining, and checking the whole against what is asked as the teams' "
    "work arrives. The sub-teams decide for themselves whether to split "
    "further.\n\n"
)
SPLIT_TANDEM = (
    "How to organise this work: it is given to you to be built by a team. "
    "Follow <WORKING_IN_TEAMS> in your instructions: survey what is asked, "
    "write the spec and the contracts, commit the running skeleton with the "
    "one way to check the whole, then propose sub-teams by architecture. Do "
    "not build the work before you split. While the sub-teams build their "
    "areas, build the common parts yourself, commit each as soon as it works, "
    "and join and check the whole as their work arrives. The sub-teams decide "
    "for themselves whether to split further.\n\n"
)
SPLIT_SLICES = (
    "How to organise this work: it is given to you to be built by a team. "
    "Follow <WORKING_IN_TEAMS> in your instructions: survey what is asked, "
    "write the spec and the contracts, commit the running skeleton with the "
    "one way to check the whole, then propose sub-teams by architecture. Do "
    "not build the work before you split, and keep no core for yourself: each "
    "common part belongs to one sub-team. Give each team the thinnest slice of "
    "its area first, join the slices into the first whole that works, then "
    "give the depth. The sub-teams decide for themselves whether to split "
    "further.\n\n"
)
SPLIT_CORE = (
    "How to organise this work: it is given to you to be built by a team. "
    "Follow <WORKING_IN_TEAMS> in your instructions: build a small whole that "
    "works yourself, then write into the spec what is still missing and give "
    "those areas to sub-teams by architecture, on top of what runs. Do not "
    "finish it alone. After the split your own work is the common parts, the "
    "joining, and checking the whole against what is asked as the teams' work "
    "arrives: after each accept, build the whole, run your check, and give "
    "the next task by where it falls shortest. The sub-teams decide for "
    "themselves whether to split further.\n\n"
)


# Several tasks land together, but each is graded alone, against its own tests:
# work for a later task can break an earlier task's tests, and teams merge each
# other's work as they go. So each task is submitted as the session's starting
# point plus the commits made for that task, which the agents label.
TASK_LABEL = "Task"

ONE_TASK_PER_COMMIT = (
    "- Each task is graded on its own: the system submits it as the repository "
    "as it was when you started plus the commits made for that task, in their "
    "order. So never put two tasks' work into one commit, and end every commit "
    f"message with the line `{TASK_LABEL}: <task id>` naming the one task it "
    f"belongs to. Use `{TASK_LABEL}: shared` only for what every task needs. A "
    "task's commits must build and pass its tests without the other tasks' "
    "commits. Repeat this rule in every task you give a sub-team.\n"
)


def task_commits(repo: Path, base: str, names: list[str]) -> dict[str, dict]:
    """A commit per task holding `base` plus that task's own commits.

    A commit belongs to the tasks its `Task:` line names; one that names none
    of them, or says `shared`, goes into every task. A task with no commit of
    its own, or whose commits do not apply without the others, is left out.
    """
    commits: list[tuple[str, set[str]]] = []
    log = git(repo, "log", "--reverse", "--topo-order", "--no-merges",
              "--format=%H%x00%B%x01", f"{base}..HEAD")
    for entry in log.split("\x01"):
        commit, _, message = entry.strip().partition("\x00")
        if not commit:
            continue
        said: set[str] = set()
        for line in message.splitlines():
            label, _, value = line.strip().partition(":")
            if label == TASK_LABEL:
                said |= {one.strip() for one in value.split(",")} & set(names)
        commits.append((commit, said))
    found: dict[str, dict] = {}
    where = repo / ".git" / "director-eval-submit"
    for name in names:
        own = [commit for commit, said in commits if name in said]
        if not own:
            continue
        picked = [commit for commit, said in commits if name in said or not said]
        git(repo, "worktree", "remove", "--force", str(where))
        git(repo, "worktree", "add", "--detach", str(where), base)
        applied = subprocess.run(
            ["git", "-C", str(where), "-c", "user.name=director-eval",
             "-c", "user.email=director-eval@localhost", "cherry-pick",
             "--allow-empty", "--keep-redundant-commits", *picked],
            capture_output=True, text=True,
        )
        if applied.returncode == 0:
            found[name] = {"commit": git(where, "rev-parse", "HEAD"), "own_commits": len(own),
                           "shared_commits": len(picked) - len(own)}
        git(repo, "worktree", "remove", "--force", str(where))
    return found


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
            (args.price_in, args.price_out, *([args.price_cache_read] if args.price_cache_read is not None else []))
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
        self.nudges = 0
        self.closed = False
        os.environ["DIRECTOR_EVAL_WEB_REFUSED"] = str(self.out / "web_refused.log")
        self.stopped_by = ""
        self.where = ""

    def log(self, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def open_session(self, api: Api, task: str) -> dict:
        status, org = api.call("GET", "/api/director/org")
        if status == 200 and org.get("root_id"):
            if org.get("paused"):
                # The server ended in the middle of the org's work.
                api.call("POST", "/api/director/org/resume")
                self.log("the org was paused; resumed")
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
                        "agent": agent_request(self.args, self.where),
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
        idle_since: float | None = None
        closing = deadline - self.args.grace if self.args.grace else None
        while time.time() < deadline:
            status, body = api.call("GET", f"/api/director/org/sessions/{session_id}")
            if status != 200:
                self.log(f"the session is gone ({status})")
                outcome = "lost"
                break
            session = body
            if closing is not None and time.time() >= closing:
                closing = None
                self.close(api, session)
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
            sent_back = session.get("review") == "changes_requested"
            if session.get("status") != "idle" or (session.get("review") and not sent_back):
                idle_since = None
            elif idle_since is None:
                idle_since = time.time()
            elif time.time() - idle_since > self.args.idle_nudge:
                idle_since = None
                self.nudges += 1
                if self.nudges > MOST_ANSWERS:
                    self.log("the IC keeps ending its turn without submitting: giving up")
                    outcome = "blocked"
                    break
                status, _ = api.call(
                    "POST",
                    f"/api/conversations/{session['conversation_id']}/events",
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": SENT_BACK if sent_back else NUDGE}],
                        "run": True,
                    },
                )
                self.log(f"the session sat idle without a submission: told the IC to go on ({status})")
            outcome = self.over_budget(conversations)
            if outcome:
                break
            outcome = "timeout"
            time.sleep(self.args.poll)
        trace.close()
        return outcome, session

    def close(self, api: Api, session: dict) -> None:
        """Tell every IC that the run is about to end, so that it ends on a commit."""
        minutes = max(round(self.args.grace / 60), 1)
        told = 0
        for team in session["teams"]:
            lead = team.get("id", "").startswith("root@")
            for agent in team.get("agents") or []:
                if agent.get("role") != "ic" or not agent.get("conversation_id"):
                    continue
                text = CLOSING.format(minutes=minutes, role=CLOSING_LEAD if lead else CLOSING_TEAM)
                try:
                    status, _ = api.call(
                        "POST",
                        f"/api/conversations/{agent['conversation_id']}/events",
                        {"role": "user", "content": [{"type": "text", "text": text}], "run": True},
                        timeout=20,
                    )
                except OSError as problem:
                    # An agent inside a long tool call (waiting for the agents
                    # it started) takes no message until the call is over.
                    self.log(f"the closing notice did not reach {agent['conversation_id']}: {problem}")
                    continue
                told += status == 200
        self.closed = True
        self.log(f"{minutes} minutes are left: told {told} ICs to finish and commit")

    def start(self) -> tuple[Server, str] | None:
        """Start the server, unless the budget is already spent."""
        head = git(self.repo, "rev-parse", "HEAD")
        server = Server(
            self.sdk, self.state, self.repo, self.out / "server.log",
            self.args.max_concurrent_runs,
        )
        if self.ledger is not None and self.ledger.spent() >= self.ledger.cap:
            self.log(f"not started: the budget of ${self.ledger.cap:.2f} is already spent")
            (self.out / "result.json").write_text(
                json.dumps({"outcome": "budget", "landed": False, "error": "budget spent before start"}, indent=2) + "\n"
            )
            return None
        self.log(f"repo {self.repo} at {head[:12]}; sdk {sdk_commit(self.sdk)[:12]}")
        server.start()
        self.log(f"director server on {server.url}")
        return server, head

    def one_session(self, api: Api, server: Server, task: str, head: str) -> tuple[str, dict, str]:
        """Open a session with the task and watch it to its end."""
        outcome, session, error = "error", {}, ""
        try:
            session = self.open_session(api, task)
            self.log(f"session {session['id']} opened")
            outcome, session = self.watch(api, session["id"], head, server.conversations)
        except Exception as problem:  # noqa: BLE001 - the run must still report
            error = f"{type(problem).__name__}: {problem}"
            self.log(f"failed: {error}")
        if outcome in ("budget", "cost_limit"):
            # At once: every further model call is money over the limit.
            server.stop()
        return outcome, session, error

    def salvage(self, usage: dict) -> dict | None:
        """Put the session's unaccepted work into the repository's checkout.

        For a benchmark that gives credit for part of a task: a run that was
        cut off has landed nothing. Its work is in the checkout of the session
        IC, committed or not, which the sub-teams that share that checkout
        write in too, and in the checkout of each sub-team that has its own.

        Nothing here raises: a git step that fails is logged and returned
        under ``errors``, and the run ends as it would have.
        """
        errors: list[str] = []

        def step(what: str, where: Path, *args: str) -> str | None:
            done = subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True)
            if done.returncode:
                said = " ".join((done.stderr.strip() or done.stdout.strip()).split())
                errors.append(f"{what}: {said or 'git exited ' + str(done.returncode)}")
                self.log(f"salvage failed: {errors[-1]}")
                return None
            return done.stdout.strip()

        def commit_leftovers(what: str, checkout: Path) -> list[str]:
            if self.closed:
                # The agents were told to commit what builds: what is still
                # loose is what they did not finish.
                return []
            if step(f"stage {what}", checkout, "add", "-A") is None:
                return []
            staged = step(f"list {what}", checkout, "diff", "--cached", "--name-only")
            if not staged:
                return []
            done = step(f"commit {what}", checkout, "-c", "user.name=director-eval",
                        "-c", "user.email=director-eval@localhost", "-c", "core.hooksPath=/dev/null",
                        "commit", "-q", "-m", "Work in progress when the run ended")
            return staged.splitlines() if done is not None else []

        result: dict = {"head": None, "committed_files": [], "merged": [], "left_behind": [], "errors": errors}
        agents = usage.get("agents") or []
        ic = next((a for a in agents if a.get("role") == "session-ic"), None)
        if ic is None:
            errors.append("the run has no session IC to take work from")
            self.log(f"salvage failed: {errors[-1]}")
            return result
        branch_of = {f"openhands/{uuid.UUID(a['conversation_id'])}": a for a in agents}
        session_branch = f"openhands/{uuid.UUID(ic['conversation_id'])}"
        checkouts: dict[str, Path] = {}
        where = None
        for line in (step("list checkouts", self.repo, "worktree", "list", "--porcelain") or "").splitlines():
            if line.startswith("worktree "):
                where = Path(line[len("worktree "):])
            elif line.startswith("branch refs/heads/") and where is not None:
                checkouts[line[len("branch refs/heads/"):]] = where
        session = checkouts.get(session_branch)
        if session is None:
            errors.append(f"no checkout is on the session's branch {session_branch}")
            self.log(f"salvage failed: {errors[-1]}")
        else:
            result["committed_files"] += commit_leftovers("the session's checkout", session)
            for branch, checkout in checkouts.items():
                if branch == session_branch or branch not in branch_of:
                    continue
                team = branch_of[branch].get("team") or branch
                result["committed_files"] += commit_leftovers(f"the checkout of {team}", checkout)
                merged = step(f"merge the work of {team}", session, "-c", "user.name=director-eval",
                              "-c", "user.email=director-eval@localhost", "-c", "core.hooksPath=/dev/null",
                              "merge", "-q", "--no-edit", branch)
                if merged is None:
                    step(f"undo the merge of {team}", session, "merge", "--abort")
                    result["left_behind"].append(team)
                else:
                    result["merged"].append(team)
        before = git(self.repo, "rev-parse", "HEAD")
        # The checkout takes the session's tree as it is: a file an agent
        # committed replaces an untracked one of that name in the checkout
        # (a benchmark's own `./executable`), which a merge would refuse.
        follows = subprocess.run(
            ["git", "-C", str(self.repo), "merge-base", "--is-ancestor", "HEAD", session_branch],
            capture_output=True,
        ).returncode == 0
        if not follows and session is not None:
            # Work accepted earlier landed in the checkout as a commit of its
            # own, which the session's branch does not hold: take it in first.
            follows = step("take what landed earlier into the session's work", session,
                           "-c", "user.name=director-eval", "-c", "user.email=director-eval@localhost",
                           "-c", "core.hooksPath=/dev/null", "merge", "-q", "--no-edit", before) is not None
            if not follows:
                step("undo taking in what landed earlier", session, "merge", "--abort")
        if (
            follows
            and step("bring the session's work into the checkout", self.repo,
                     "reset", "-q", "--hard", session_branch) is not None
        ):
            head = git(self.repo, "rev-parse", "HEAD")
            if head != before:
                result["head"] = head
                self.log(f"salvaged unaccepted work: {before[:12]} -> {head[:12]}, "
                         f"{len(result['committed_files'])} uncommitted files with it")
        return result

    def finish(self, server: Server, outcome: str, error: str, head_at_start: str,
               started: float, places: dict, more: dict) -> int:
        """Report on the run from what it left, then stop the server."""
        api = Api(server.url) if server.process is not None else None
        usage = team_usage(api, places, server.conversations, self.price) if places else {}
        server.stop()
        salvaged = None
        if self.args.salvage and outcome not in ("landed", "done"):
            salvaged = self.salvage(usage)
        if self.args.drop_worktrees:
            # Each is a full checkout; what was accepted is in the repository.
            shutil.rmtree(self.state / "worktrees", ignore_errors=True)
            git(self.repo, "worktree", "prune")
        self.cost = run_cost(server.conversations, self.price)
        if self.ledger is not None:
            self.ledger.record(self.cost)
        head = git(self.repo, "rev-parse", "HEAD")
        result = {
            "outcome": outcome,
            "error": error,
            "landed": outcome in ("landed", "done"),
            # Unaccepted work put into the checkout all the same (--salvage).
            "salvaged": salvaged,
            "repo": str(self.repo),
            "head_at_start": head_at_start,
            "head_at_end": head,
            "sdk_commit": sdk_commit(self.sdk),
            "model": self.args.model,
            "max_depth": self.args.max_depth,
            "split_hint": bool(self.args.split_hint),
            "split_when": self.args.split_when if self.args.split_hint else None,
            "resumed": bool(self.args.resume),
            "wall_seconds": round(time.time() - started, 1),
            **more,
            "usage": usage.get("usage"),
            "cost": round(self.cost, 6),
            "budget": (
                {"file": str(self.ledger.path), "cap": self.ledger.cap, "spent": self.ledger.spent()}
                if self.ledger is not None
                else None
            ),
            "used_teams": usage.get("used_teams"),
            # How agents were held to their folders: "sandbox", or "checks"
            # where the machine has no bubblewrap (as in a task container).
            "confinement": sorted(
                {t.get("boundary_enforcement") for t in places.get("teams") or []} - {None}
            ),
            "escalations_answered_for_the_human": self.answered,
            "times_the_ic_was_told_to_go_on": self.nudges,
            "network": self.network(),
            "web_tools_refused": self.web_refused(),
            "traces": str(Path(self.args.traces).resolve()) if self.args.traces else None,
        }
        (self.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        (self.out / "team_usage.json").write_text(json.dumps(usage, indent=2) + "\n")
        self.log(
            f"{outcome}: head {head_at_start[:12]} -> {head[:12]}, "
            f"used_teams={usage.get('used_teams')}, ${self.cost:.2f}, {result['wall_seconds']}s"
        )
        if self.args.traces:
            from director_eval_driver.traces import save

            self.log_file.flush()
            save(self.out, Path(self.args.traces))
        return {"landed": 0, "done": 0, "budget": 3, "cost_limit": 3}.get(outcome, 1)

    def run(self) -> int:
        self.where = self.where_you_work()
        task = self.rules() + Path(self.args.prompt_file).read_text()
        started = time.time()
        begun = self.start()
        if begun is None:
            return 3
        server, head = begun
        outcome, session, error = self.one_session(Api(server.url), server, task, head)
        return self.finish(
            server, outcome, error, head, started, session,
            {
                "session_id": session.get("id"),
                "session_status": session.get("status"),
                "session_review": session.get("review"),
            },
        )

    # --- a queue of tasks that grows while the run goes on ---

    def waiting_tasks(self) -> list[tuple[str, str]]:
        """(id, where its description is) of each listed task not yet submitted."""
        try:
            listed = re.findall(
                r"^- (\S+): See SRS at (\S+)", Path(self.args.queue).read_text(), re.M
            )
        except OSError:
            return []
        return [
            (name, where)
            for name, where in listed
            if not git(self.repo, "tag", "-l", self.args.tag_prefix + name)
        ]

    def queue_task(self, tasks: list[tuple[str, str]], rules: str) -> str:
        listed = "\n".join(f"- {name}: requirements in {where}" for name, where in tasks)
        return (
            "Implement the tasks listed here, all of them, in the repository.\n\n"
            f"{listed}\n\n"
            "How this run differs from the instructions further down, which were "
            "written for a single agent:\n"
            "- Work only on the tasks listed above. Do not poll the task queue and "
            "do not wait for further tasks: they come as a new request.\n"
            f"- Never create a git tag. The system submits each task (tag "
            f"`{self.args.tag_prefix}<task id>`) itself once your work was reviewed, "
            "accepted and merged; a submission cannot be changed afterwards.\n"
            "- Commit your work as usual. Only what is committed is merged.\n"
            f"{ONE_TASK_PER_COMMIT if len(tasks) > 1 else ''}\n"
            "--- Instructions of the benchmark ---\n\n"
            f"{rules}"
        )

    def network(self) -> dict | None:
        """The hosts the run could reach, and what else was tried."""
        if self.args.net_allow is None:
            return None
        log = self.out / "net_refused.log"
        refused = sorted(set(log.read_text().splitlines())) if log.exists() else []
        return {"allowed": [h.strip() for h in self.args.net_allow.split(",")], "refused": refused}

    def web_refused(self) -> list[str]:
        """The web searches and fetches an agent CLI asked for and was refused."""
        log = self.out / "web_refused.log"
        if not log.exists():
            return []
        return [
            f"{call.get('title')}: {json.dumps(call.get('input'))[:200]}"
            for call in map(json.loads, log.read_text().splitlines())
        ]

    def where_you_work(self) -> str:
        """What every agent is told of its checkout, and of the task's files
        that git does not hold and so no checkout has."""
        # Left where they are: one may be closed to reading, which a copy
        # would need (a program given to be run and not taken apart).
        kept = self.repo
        listed = git(self.repo, "ls-files", "--others", "--exclude-standard", "-z")
        names = sorted(name for name in listed.split("\0") if name)
        if names:
            self.log(f"not in git, pointed out to the agents: {', '.join(names[:20])}")
        shown = [f"  - `./{name}` is `{kept / name}`" for name in names[:20]]
        if len(names) > 20:
            shown.append(f"  - and {len(names) - 20} more, under the same paths")
        given = GIVEN_FILES.format(kept=kept, files="\n".join(shown)) if names else ""
        return WHERE_YOU_WORK.format(repo=self.repo, given=given)

    def rules(self, split: bool = True) -> str:
        hint = ""
        if self.args.split_hint and split:
            hint = {
                "always": SPLIT_ALWAYS,
                "core": SPLIT_CORE,
                "tandem": SPLIT_TANDEM,
                "slices": SPLIT_SLICES,
            }.get(
                self.args.split_when, SPLIT_HINT
            )
        if hint and self.args.agent_json:
            # An agent given whole takes no advice from here: it goes in the task.
            hint = split_advice(self.args.split_when) + "\n\n" + hint
        where = self.where + "\n" if self.where and self.args.agent_json else ""
        return where + (NO_WEB if self.args.no_web else "") + hint

    def run_queue(self) -> int:
        self.where = self.where_you_work()
        prompt = Path(self.args.prompt_file).read_text()
        started = time.time()
        begun = self.start()
        if begun is None:
            return 3
        server, head_at_start = begun
        api = Api(server.url)
        record = self.out / "queue_sessions.json"
        sessions = json.loads(record.read_text()) if record.exists() else []
        outcome, error = "done", ""
        quiet_since = time.time()
        deadline = started + self.args.timeout
        while True:
            tasks = self.waiting_tasks()
            if not tasks:
                # New tasks appear once the system has taken in a submission.
                if time.time() - quiet_since > self.args.queue_idle:
                    self.log("no task has been waiting for a while: done")
                    break
                if time.time() > deadline:
                    outcome = "timeout"
                    break
                time.sleep(min(self.args.poll * 5, 15))
                continue
            names = [name for name, _ in tasks]
            self.log(f"tasks waiting: {', '.join(names)}")
            head = git(self.repo, "rev-parse", "HEAD")
            self.args.timeout = max(deadline - time.time(), 1)
            # One task alone is not worth a split.
            rules = self.rules(split=len(tasks) > 1) + prompt
            outcome, session, error = self.one_session(api, server, self.queue_task(tasks, rules), head)
            entry = {"session_id": session.get("id"), "tasks": names, "outcome": outcome,
                     "review": session.get("review"), "submitted": [], "submitted_at": {}}
            if outcome == "landed":
                # A task whose own commits cannot be told apart is submitted
                # with the whole session.
                apart = task_commits(self.repo, head, names) if len(names) > 1 else {}
                at_head = git(self.repo, "rev-parse", "HEAD")
                for name in names:
                    one = apart.get(name) or {"commit": at_head, "own_commits": None}
                    git(self.repo, "tag", self.args.tag_prefix + name, one["commit"])
                    entry["submitted"].append(name)
                    entry["submitted_at"][name] = one
                self.log("submitted: " + ", ".join(
                    f"{name} at {entry['submitted_at'][name]['commit'][:12]}"
                    + (f" ({apart[name]['own_commits']} own commits)" if name in apart
                       else "" if len(names) == 1 else " (session head)")
                    for name in names))
            sessions.append(entry)
            record.write_text(json.dumps(sessions, indent=2) + "\n")
            if outcome != "landed":
                break
            outcome, quiet_since = "done", time.time()
        # Every session's places together, so that each agent is counted where it sat.
        places: dict = {}
        if server.process is not None:
            status, body = api.call("GET", "/api/director/org/sessions")
            if status == 200 and body:
                places = {
                    "team_id": body[0].get("team_id"),
                    "teams": [team for one in body for team in one.get("teams") or []],
                }
        return self.finish(server, outcome, error, head_at_start, started, places,
                           {"sessions": sessions})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="director-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="work through a queue of tasks that grows while the run goes on")
    queue.add_argument("--queue", required=True, help="the queue file, one '- <id>: See SRS at <path>' line per waiting task")
    queue.add_argument("--tag-prefix", default="agent-impl-", help="a task is submitted by the tag <prefix><id>")
    queue.add_argument("--queue-idle", type=float, default=600, help="seconds without a waiting task after which the run is done")
    run = commands.add_parser("run", help="run the director on one repository and task")
    for run in (run, queue):
        _shared(run)
    args = parser.parse_args(argv)
    if not args.sdk:
        parser.error("--sdk or $DIRECTOR_SDK is required")
    if not args.model and not args.agent_json:
        parser.error("--model, $DIRECTOR_MODEL or --agent-json is required")
    if bool(args.budget_file) != (args.budget_usd is not None):
        parser.error("--budget-file and --budget-usd go together")
    if args.net_allow is not None:
        from director_eval_driver import netbox

        if netbox.INSIDE not in os.environ:
            if argv is not None:
                sys.argv = [sys.argv[0], *argv]
            return netbox.run_boxed(
                [h.strip() for h in args.net_allow.split(",")], args.overlay or [], Path(args.out).resolve()
            )
        netbox.use_proxy_inside()
    runner = Run(args)
    return runner.run_queue() if args.command == "queue" else runner.run()


def _shared(run: argparse.ArgumentParser) -> None:
    run.add_argument("--repo", required=True, help="git repository to work in; its checkout receives the result")
    run.add_argument("--prompt-file", required=True, help="file with the task")
    run.add_argument("--out", required=True, help="directory for the report and the kept state")
    run.add_argument("--sdk", default=os.environ.get("DIRECTOR_SDK"), help="software-director-sdk checkout (or $DIRECTOR_SDK)")
    run.add_argument("--state", help="server state directory (default OUT/state)")
    run.add_argument("--title", default="Bench", help="name of the org's top team")
    run.add_argument("--model", default=os.environ.get("DIRECTOR_MODEL"), help="LiteLLM model name (or $DIRECTOR_MODEL)")
    run.add_argument("--base-url", default=os.environ.get("DIRECTOR_BASE_URL"))
    run.add_argument("--api-key-env", default="DIRECTOR_API_KEY", help="name of the variable that holds the API key")
    run.add_argument("--llm-json", help="further LLM fields as JSON, e.g. '{\"reasoning_effort\": \"high\"}' (the default is medium, as in Claude Code)")
    run.add_argument("--agent-json", help="file with a whole agent to use instead (e.g. an ACPAgent)")
    run.add_argument("--max-depth", type=int, help="most levels of teams; 1 forbids sub-teams")
    run.add_argument("--max-teams", type=int)
    run.add_argument("--cost-limit", type=float, help="dollars this run may spend; reaching it ends the run")
    run.add_argument("--budget-file", help="ledger shared by runs; with --budget-usd, no run goes on once their total reaches it")
    run.add_argument("--budget-usd", type=float, help="the cap of the ledger in dollars")
    run.add_argument("--price-in", type=float, help="dollars per million input tokens, for a model with no known price")
    run.add_argument("--net-allow", metavar="HOSTS",
                     help="run with no network except these hosts and their subdomains (comma separated; "
                          "needs bubblewrap). What was refused is listed in result.json.")
    run.add_argument("--overlay", action="append", metavar="FILE=PATH",
                     help="with --net-allow: FILE is seen at PATH during the run (e.g. an agent's settings)")
    run.add_argument("--traces", metavar="DIR",
                     help="when the run ends, copy its record there (results, logs, every agent's events; "
                          "not the checkouts): see director_eval_driver/traces.py")
    run.add_argument("--command-wait", type=float, default=300,
                     help="seconds an agent waits on one command before it is handed back still running; 0 for no limit")
    run.add_argument("--context-tokens", type=int, default=0,
                     help="tokens of history, as the provider counts them, past which an agent's older "
                          "turns are summarised; 0 keeps all of it")
    run.add_argument("--idle-nudge", type=float, default=180,
                     help="seconds a session may sit idle, unsubmitted, before its IC is told to go on")
    run.add_argument("--split-when", choices=sorted(WHETHER_TO_SPLIT), default="free",
                     help="with --split-hint: `free` leaves splitting to each team, `early` asks "
                          "for the choice right after the survey, before anything is built, "
                          "`always` also gives the task as one to be built by sub-teams, `core` as "
                          "one where the lead builds a small working whole first and sub-teams "
                          "take what is missing, `tandem` as one where the lead splits at once "
                          "and builds the common parts while the sub-teams build theirs, `slices` "
                          "as one where the sub-teams build the first working whole too")
    run.add_argument("--split-hint", action="store_true",
                     help="tell the lead to split the work among sub-teams by the parts of the repository it touches")
    run.add_argument("--no-web", action="store_true",
                     help="tell the agents to work from the repository alone, and refuse the web search and "
                          "fetch of an agent CLI (--agent-json); lookups are reported either way")
    run.add_argument("--price-out", type=float, help="dollars per million output tokens")
    run.add_argument("--price-cache-read", type=float,
                     help="dollars per million cached input tokens (default: a tenth of --price-in, writes at 1.25)")
    run.add_argument("--max-concurrent-runs", type=int, default=10, help="agents that may run at once")
    run.add_argument("--sub-agents", action="store_true",
                     help="give every agent the `task` tool, which starts agents held as itself, "
                          "and say what it is for")
    run.add_argument("--timeout", type=float, default=3600, help="seconds until the run is given up")
    run.add_argument("--grace", type=float, default=0,
                     help="seconds before the timeout at which every IC is told to finish and commit; "
                          "salvage then takes committed work only")
    run.add_argument("--poll", type=float, default=2.0, help="seconds between looks at the session")
    run.add_argument("--salvage", action="store_true",
                     help="when the run ends without landing, put the session's unaccepted work into the checkout")
    run.add_argument("--drop-worktrees", action="store_true", help="remove the agents' checkouts from the kept state at the end")
    run.add_argument("--resume", action="store_true", help="open a further session on the same state")


if __name__ == "__main__":
    sys.exit(main())
