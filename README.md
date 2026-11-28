# DirectorEvalDriver

Runs the agent-director headlessly, as a command-line harness, so that
benchmarks can treat it the way they treat `claude` or `codex`. It also reports
whether the org actually used its teams, and it caps what a set of runs may
spend.

It changes nothing in the director: it starts a server from a
`software-director-sdk` checkout and talks to it over HTTP. It needs only the
Python standard library.

## One run

```bash
conda activate director-eval
export ANTHROPIC_API_KEY=...
python -m director_eval_driver run \
  --repo /path/to/git/repo --prompt-file task.md --out out/run1 \
  --sdk ../../software-director-sdk \
  --model anthropic/claude-sonnet-5-5 --api-key-env ANTHROPIC_API_KEY
```

The driver starts a server over a state directory of its own (`OUT/state`),
opens an org on the repository with the task, answers what waits on the human,
and ends when the session's work was accepted and merged into the repository's
checkout, or on `--timeout`. Exit code 0 means it landed, 1 that it did not,
3 that a spending limit ended it.

| File in `OUT` | What it holds |
|---|---|
| `result.json` | outcome, cost, tokens, SDK commit, escalations answered for the human |
| `team_usage.json` | whether and how the org used its teams (below) |
| `session_trace.jsonl` | the session each time it changed |
| `driver.log`, `server.log` | the driver's and the server's own output |
| `state/` | the server's state: every agent's conversation events |

Useful options: `--max-depth 1` forbids sub-teams (a solo director, for
comparison); `--split-hint` gives every agent, at any level, standing advice on working
in teams: when to split, by architecture, with contracts that carry worked
examples, a running skeleton first, and integration as work arrives (left
alone, the director almost never splits); `--salvage` puts the work of a run
that was cut off into the checkout, committed or not, and records what it
took and any step that failed under `salvaged` in `result.json`;
`--command-wait` and `--context-tokens` limit how long an agent waits on one
command and how much history it keeps; `--agent-json FILE` replaces the agent (for example an ACP agent);
`--llm-json '{"reasoning_effort": "high"}'` adds LLM fields (the agents run at
`medium` by default, Claude Code's own default, not the SDK's `high`);
`--drop-worktrees` removes the agents' checkouts from the kept state.

`director-eval queue` is the same for a queue of tasks that grows while the
run goes on (SWE-Milestone): each session takes the tasks that wait, and the
driver submits them by git tag once the work landed.

Tasks that land together are still graded one by one, each against its own
tests, and work for one task can break another's tests. So the agents are told
to end every commit message with `Task: <task id>` (or `Task: shared`), and the
driver submits each task as the session's starting point plus that task's own
and the shared commits. A task whose commits are not labelled, or do not apply
without the others, is submitted with the whole session; `queue_sessions.json`
says which under `submitted_at`.

## Did the org use its teams?

`team_usage.json` is built from what the run leaves behind: each agent's tool
calls, the final session, the org's history and its message threads.

- `used_teams`: true when a sub-team was given a task and ran agents of its own.
- `summary`: sub-teams started and never started, deepest level, proposals,
  approvals, declines, tasks given to teams, messages up or down, escalations,
  reviews asked and given, work sent back, team tool calls against other tool
  calls.
- `tool_calls_by_role`: the same calls by who made them (`session-ic`,
  `session-manager`, `sub-team-ic`, `division-lead-ic`, ...).
- `sub_teams`, `reviews`, `agents` (tokens and cost each), `org_history`,
  `message_threads`.

Even a run that never splits has one review: a second agent reviews the
session's work before it lands. So `reviews_given: 1` with `used_teams: false`
is a solo run.

## Spending limits

- `--cost-limit N`: dollars one run may spend.
- `--budget-file F --budget-usd N`: a ledger shared by every run that names
  it. No run starts once the total reached the cap, and a running one is
  killed when it does.

The driver counts cost itself on every poll, from the agents' saved usage, and
takes the larger of the server's figure and its own estimate from tokens
(`director_eval_driver/budget.py` has the price table; `--price-in/--price-out`
override it). What is in flight when a run is killed is still spent, so keep
the cap below the money that is really there, and set a spend limit on the API
workspace in the Claude Console as the backstop.

## Agents that are not a LiteLLM model

`--agent-json FILE` gives the org a whole agent instead of `--model`, for
example Cursor's CLI over ACP:

```json
{"kind": "ACPAgent", "acp_server": "custom", "acp_command": ["cursor-agent", "acp"],
 "acp_model": "grok-4.7[context=256k,reasoning_effort=high,fast=true]"}
```

Such an agent runs its own tools and may report no usage. The driver then

- counts the director's tools from the agent's tool-call events (its own tools
  appear as `own:<kind>` in `team_usage.json`), and
- estimates tokens from the text of the events and prices them with
  `--price-in/--price-out` (dollars per million tokens). `usage.estimated` is
  true in that case. The figure keeps the budget ledger working; it is not a
  bill, and a subscription may charge nothing per token.

## Do teams beat a single agent?

The SWE-Milestone fork carries `scripts/run_director_eval.sh`, which draws
milestones from a seed, runs one arm on them under a budget, and keeps the
record. The arms run on the same milestones, model and cost cap:

| `ARM` | What runs | What the comparison shows |
|---|---|---|
| `claude-code` | the benchmark's own single agent | the reference point |
| `director-solo` | the director, sub-teams forbidden | against `claude-code`: what the review step costs or gains |
| `director-teams` | the director, every agent told how to work in teams | against `director-solo`: what teams cost or gain |
| `director` | the director as it is | whether it splits on its own |

```bash
export UNIFIED_API_KEY=$ANTHROPIC_API_KEY
for arm in claude-code director-solo director-teams; do
  ARM=$arm REPOS=go-zero NUM_TASKS=10 FRESH=1 BUDGET_USD=30 COST_LIMIT=30 \
    scripts/run_director_eval.sh
done
uv run python scripts/compare_arms.py --repo go-zero \
  claude-code=claude-code_claude-sonnet-5-5_seed20261127_n10 \
  director-solo=director-solo_claude-sonnet-5-5_seed20261127_n10 \
  director-teams=director-teams_claude-sonnet-5-5_seed20261127_n10
```

The headline of the table is the milestones resolved. It also gives the share
of new tests passing, existing tests broken, submissions that do not build,
minutes to the last submission, cost and cost per resolved milestone, sessions
landed and not, sub-teams, review rounds and findings, and how often the driver
had to step in. One run per arm does not show the spread between runs.

Every setting (seed, number of milestones, budget, per-trial limit, prices,
timeouts) is a variable at the top of the script. With `AGENT_JSON` the
director uses a whole agent in place of `MODEL`; its program and login file
are mounted into the task container and its hosts added to the container's
network whitelist.

## Keeping agents off the web

A benchmark task is usually a real change of a public project, so its answer
is one search away. Three settings, which add up:

- `--no-web` puts a rule at the top of the task (work from the repository
  alone), and for an agent CLI (`--agent-json` with an `acp_command`) puts
  `acp_no_web.py` between the SDK and the CLI: the CLI's own web search and
  fetch run on its provider's servers, and the relay refuses the permission
  the CLI asks for first. `result.json` lists them under `web_tools_refused`.
- `--net-allow HOSTS` runs the whole evaluation in a sandbox with no network
  (bubblewrap) whose only way out is a proxy that connects to those hosts and
  their subdomains. `result.json` lists what else was tried under
  `network.refused`. For Cursor's CLI:
  `api2.cursor.sh,api2direct.cursor.sh,api3.cursor.sh,api5.cursor.sh,repo42.cursor.sh`.
  `--overlay FILE=PATH` shows FILE at PATH inside the sandbox.
- `team_usage.json` lists under `web_lookups` every search, fetch and outside
  host in a command that an agent got through with.

## ProgramBench

Fork: `../ProgramBench-edit`. A task gives an executable and its documentation;
the agent writes a program that behaves the same, with no internet. The fork's
`scripts/run_director_eval.sh` runs one arm (`ARM=claude-code`,
`director-solo` or `director-teams`) on tasks named in `INSTANCES` or drawn at
random (`NUM_TASKS`, `SEED`, and `DIFFICULTY` or `LANGUAGE` to narrow), grades
them with the benchmark's own `programbench eval`, and `scripts/compare_arms.py`
puts the arms side by side.

The task container runs with `--network none`. The director is installed into
an image built on the task's own (`scripts/director/Dockerfile`), and the model's
API is reached through the relay of `--net-allow`, whose two halves also run
alone:

```bash
python -m director_eval_driver.netbox serve /tmp/dn/s --allow api.anthropic.com --log refused.log   # host
python -m director_eval_driver.netbox forward /net/s --port 3128   # in the container, /tmp/dn mounted at /net
```

The driver inside the container needs no `forward`: with `--net-allow` and
`DIRECTOR_EVAL_NET_SOCKET=/net/s` it uses the socket itself.

Example calls of all of this are in `../../scripts/eval_*.sh`.

## Where results are kept

`--traces DIR` copies the record of a run to DIR when it ends: `result.json`,
`team_usage.json`, the logs, what was refused, the org's final state and every
agent's events (`state/conversations/<id>/events/*.json`). It leaves out the
per-agent checkouts, which make up most of `--out`. `python -m
director_eval_driver.traces OUT DEST` does the same for a run that is over.

The SWE-Milestone script keeps everything under `data/DirectorEvalResults/`
beside `benchmarks/` (`RESULTS_ROOT`):

```
data/
  SWE-Milestone-data/             the benchmark's data (SWE_MILESTONE_DATA_ROOT)
  DirectorEvalResults/
    swe-milestone/<trial>/        sample, settings, budget.json, summary.json,
                                  trials/<repo>/<trial>/{evaluation,log,director}/
    programbench/<run>/           settings, sample, budget.json,
                                  <task>/{submission.tar.gz,<task>.eval.json,director/}
```

## Tests

```bash
python -m pytest        # real server, scripted model (tests/stub_llm.py): no tokens
```

## SWE-Milestone

Fork: `../SWE-Milestone-edit`. Data:
`../../data/SWE-Milestone-data` (Hugging Face, at tag v1.0.2). Agents run inside the
task container, so the adapter installs the director there from the mounted
SDK checkout (a few minutes per trial).

```bash
cd ../SWE-Milestone-edit && uv sync --extra dev
# .env_private holds SWE_MILESTONE_DATA_ROOT
./scripts/pull_data.sh && ./scripts/pull_images.sh --repo navidrome   # may need: docker login

# Setup check, no model: submits the first milestone unchanged.
uv run python scripts/run_all.py --config trial_configs/noop.yaml --repos navidrome --milestones 1

# The director.
export UNIFIED_API_KEY=$ANTHROPIC_API_KEY
export DIRECTOR_BUDGET_FILE=$HOME/director-budget.json DIRECTOR_BUDGET_USD=150
uv run python scripts/run_all.py --config trial_configs/director_sonnet-5.5.yaml \
  --repos navidrome --milestones 3

# Baseline: one of the shipped configs, e.g. Claude Code.
uv run python scripts/run_all.py --config trial_configs/claude-code_opus-4.8.yaml \
  --repos navidrome --milestones 3

# Results
uv run python -m harness.e2e.collect_results --workspace-root $SWE_MILESTONE_DATA_ROOT \
  --trials <trial name> --trial-type e2e
```

The benchmark expects one continuous agent that tags each milestone itself.
With the director, each session of one org takes the milestones that are
waiting, and the driver creates the `agent-impl-<milestone>` tags when the
session's work was accepted and merged. The org and its memory stay from one
session to the next. The reports land on the host in
`<data root>/<repo>/e2e_trial/<trial>/e2e_workspace/director/`.
