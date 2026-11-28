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
  --sdk ../software-director-sdk \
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
comparison); `--agent-json FILE` replaces the agent (for example an ACP agent);
`--llm-json '{"reasoning_effort": "high"}'` adds LLM fields;
`--drop-worktrees` removes the agents' checkouts from the kept state.

`director-eval queue` is the same for a queue of tasks that grows while the
run goes on (SWE-Milestone): each session takes the tasks that wait, and the
driver submits them by git tag once the work landed.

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

## Fixed random samples

Both benchmark forks carry a script that draws a sample from a seed, runs the
director on it under a budget, and prints one table (result, cost, whether
teams were used):

```bash
# ParallACT (branch director-runner)
SEED=20261127 NUM_TASKS=30 BUDGET_USD=20 \
  AGENT_JSON=running_instances/director_eval/agents/cursor-grok-4.7.json \
  running_instances/director_eval/run_director_eval.sh

# SWE-Milestone (branch director-agent)
SEED=20261127 NUM_TASKS=30 BUDGET_USD=20 \
  AGENT_JSON=trial_configs/director_agents/cursor-grok-4.7.json \
  AGENT_HOME_FILES=.config/cursor/auth.json \
  AGENT_DOMAINS=api2.cursor.sh,api2direct.cursor.sh,api3.cursor.sh,agentn.api5.cursor.sh,agent.api5.cursor.sh,repo42.cursor.sh \
  scripts/run_director_eval.sh
```

Every setting (seed, number of tasks, scenarios, budget, per-run limit, prices,
timeouts) is a variable at the top of each script. Without `AGENT_JSON` they
use `MODEL` and an API key. In SWE-Milestone the agent's program and its login
file are mounted into the task container, and its hosts are added to the
container's network whitelist.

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

## Where results are kept

`--traces DIR` copies the record of a run to DIR when it ends: `result.json`,
`team_usage.json`, the logs, what was refused, the org's final state and every
agent's events (`state/conversations/<id>/events/*.json`). It leaves out the
per-agent checkouts, which make up most of `--out`. `python -m
director_eval_driver.traces OUT DEST` does the same for a run that is over.

The sampling scripts of both benchmarks keep everything under
`DirectorEvalResults/` beside the repositories (`RESULTS_ROOT`):

```
DirectorEvalResults/
  parallact/<run>/        sample, settings, runs/ (bundles), eval/ (grades),
                          summary.json, traces/<turn>/ (named in each result.json)
  swe-milestone/<trial>/  sample, settings, summary.json,
                          trials/<repo>/<trial>/{evaluation,log,director}/
```

## Tests

```bash
python -m pytest        # real server, scripted model (tests/stub_llm.py): no tokens
```

## ParallACT

Fork: `../ParallACT_data_and_code_edit`, branch `director-runner`. Agents run
on the host in plain git clones; Docker is used for grading only (one image of
about 4 GB per instance, pulled when first graded).

```bash
cd ../ParallACT_data_and_code_edit && uv sync
cd running_instances/common

# The director. --model is a LiteLLM model name.
export ANTHROPIC_API_KEY=...
export DIRECTOR_BUDGET_FILE=$HOME/director-budget.json DIRECTOR_BUDGET_USD=150
uv run python run.py --harness director --model anthropic/claude-sonnet-5-5 \
  --corpus v2 --family both --num-to-run 2 --scenario oracle --timeout 3600

# The same without sub-teams (written to director-solo__<model>).
DIRECTOR_MAX_DEPTH=1 uv run python run.py --harness director ...

# Baseline on the same model: Claude Code, one agent with both requests.
CLAUDE_MAX_BUDGET_USD=5 uv run python -m engine.run --backend claude \
  --model claude-sonnet-5-5 --input-folder ../../dataset/v2/generated \
  --scenario oracle --num-to-run 2

# Grade everything that was run.
cd ../.. && uv run python -m eval.grade --corpus v2 --family both \
  --strategies concat,git-merge --jobs 4
```

Which scenario means what for the director:

- `oracle`: one org gets both principals' requests. This compares with the
  benchmark's centralized baselines (`oracle`, `orchestrator`), not with its
  decentralized ones.
- `parallel_unaware`, `parallel_aware`: one org per principal, each on its own
  clone; the grader merges their patches.
- `parallel_message*`, `parallel_sync*`: not usable yet. The `./send-msg`
  scripts are untracked files in the workspace root and do not exist in the
  checkouts the director gives its agents.

Each turn's `team_usage.json` and `result.json` are kept in the bundle under
`turns/NN_<agent>/`; the server state is under `.local/director_state/`.
Other settings: `DIRECTOR_SDK`, `DIRECTOR_EVAL_DRIVER`, `DIRECTOR_COST_LIMIT`,
`DIRECTOR_API_KEY_ENV`, `DIRECTOR_BASE_URL` (see `runners.py`).

Setup check without tokens: write a bundle from an instance's gold patches
(`outputs/final.patch` = `reconciliation_patch`) and grade it; it must pass.

## SWE-Milestone

Fork: `../SWE-Milestone-edit`, branch `director-agent`. Data:
`../SWE-Milestone-data` (Hugging Face, at tag v1.0.2). Agents run inside the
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
