"""A spending cap the driver enforces itself, across every run that shares a ledger.

The driver reads what each agent's conversation has used from the server's
state on every poll, so it does not wait for the director's own count (about
once a minute). When the ledger's total reaches the cap, the run's server is
killed. What is still in flight at that moment is spent anyway: keep the cap
below the money that is really there, and set a spend limit on the API
workspace as the backstop this file cannot be.
"""

from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

# Dollars per million tokens (input, output), first-party API, as of 2026-11-03.
# Used when the server's own price for a model is missing or lower.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-haiku-5-5": (0.1, 0.5),
    "claude-haiku-4-5": (1.0, 5.0),
}
CACHE_WRITE, CACHE_READ = 1.25, 0.1
# For an agent that reports no usage at all (Cursor over ACP): characters per
# token, and the tokens of the agent's own system prompt and tool list, which
# it sends with every step and the driver never sees.
CHARS_PER_TOKEN = 4
HIDDEN_PROMPT_TOKENS = 15_000
_estimates: dict[str, tuple[int, dict]] = {}


# What one tool result adds to the model's context at most: agents cut long
# output short, and an edit answers with a line, not with the file (its event
# carries the whole file for the interface).
MAX_RESULT_CHARS = 32_000
EDIT_RESULT_CHARS = 200


def _text_size(event: dict) -> tuple[int, int]:
    """Characters of an event that the model writes, and that it then reads."""
    kind = event.get("kind")
    if kind == "ACPToolCallEvent":
        result = len(json.dumps(event.get("raw_output") or event.get("content") or ""))
        limit = EDIT_RESULT_CHARS if event.get("tool_kind") == "edit" else MAX_RESULT_CHARS
        return len(json.dumps(event.get("raw_input") or "")), min(result, limit)
    if kind in ("MessageEvent", "SystemPromptEvent", "ActionEvent", "ObservationEvent"):
        size = len(json.dumps(event.get("llm_message") or event.get("system_prompt")
                              or event.get("action") or event.get("observation") or ""))
        return (size, 0) if event.get("source") == "agent" else (0, size)
    return 0, 0


def estimated_usage(folder: Path) -> dict:
    """Tokens of a conversation whose agent reports none, from its events.

    Every step of the agent (a tool call or a message of its own) is taken as
    one model call that reads everything before it from the cache and what is
    new since the step before at the full price. It is an estimate: the real
    bill is the provider's.
    """
    files = sorted((folder / "events").glob("*.json"))
    known = _estimates.get(str(folder))
    if known and known[0] == len(files):
        return known[1]
    context = fresh = 0  # characters the model has seen; of those, not yet read
    used = {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "llm_calls": 0}
    counted: dict[str, tuple[int, int]] = {}  # a tool call has one event per state
    for file in files:
        try:
            event = json.loads(file.read_text())
        except (OSError, ValueError):
            continue
        wrote, read = _text_size(event)
        if not wrote and not read:
            continue
        step = event.get("tool_call_id") or event.get("id")
        before = counted.get(step)
        if before is None and event.get("source") == "agent":
            cached = context // CHARS_PER_TOKEN + HIDDEN_PROMPT_TOKENS
            new = fresh // CHARS_PER_TOKEN
            used["input_tokens"] += cached + new
            used["cache_read_tokens"] += cached
            used["llm_calls"] += 1
            context, fresh = context + fresh, 0
        before = before or (0, 0)
        more_wrote, more_read = max(wrote - before[0], 0), max(read - before[1], 0)
        counted[step] = (max(wrote, before[0]), max(read, before[1]))
        used["output_tokens"] += more_wrote // CHARS_PER_TOKEN
        fresh += more_wrote + more_read
    _estimates[str(folder)] = (len(files), used)
    return used


def price_of(model: str, given: tuple[float, float] | None) -> tuple[float, float] | None:
    if given:
        return given
    # The longest name first: "claude-opus-5-5" before "claude-opus-5".
    for name in sorted(PRICES, key=len, reverse=True):
        if name in model:
            return PRICES[name]
    return None


def conversation_usage(folder: Path, price: tuple[float, float] | None = None) -> dict:
    """Tokens and dollars one conversation has used, from its saved state.

    The cost is the larger of what the server counted and an estimate from
    the tokens that takes every uncached input token as a cache write.
    """
    total = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
             "cache_write_tokens": 0, "llm_calls": 0, "cost": 0.0, "model": "", "estimated": False}
    try:
        state = json.loads((folder / "base_state.json").read_text())
    except (OSError, ValueError):
        return total
    for metrics in ((state.get("stats") or {}).get("usage_to_metrics") or {}).values():
        used = metrics.get("accumulated_token_usage") or {}
        prompt = used.get("prompt_tokens") or 0
        output = used.get("completion_tokens") or 0
        read = used.get("cache_read_tokens") or 0
        model = metrics.get("model_name") or ""
        cost = metrics.get("accumulated_cost") or 0.0
        calls = len(metrics.get("token_usages") or [])
        if not prompt and not output and metrics.get("response_latencies"):
            # The agent answered but reported no usage.
            guess = estimated_usage(folder)
            prompt, output, read = guess["input_tokens"], guess["output_tokens"], guess["cache_read_tokens"]
            calls = guess["llm_calls"]
            total["estimated"] = True
        rate = price_of(model, price)
        if rate:
            fresh = max(prompt - read, 0)
            if len(rate) > 2:  # the cache-read price is given: no surcharge assumed for writes
                estimate = (fresh * rate[0] + read * rate[2] + output * rate[1]) / 1e6
            else:
                estimate = (fresh * rate[0] * CACHE_WRITE + read * rate[0] * CACHE_READ
                            + output * rate[1]) / 1e6
            cost = max(cost, estimate)
        total["input_tokens"] += prompt
        total["output_tokens"] += output
        total["cache_read_tokens"] += read
        total["cache_write_tokens"] += used.get("cache_write_tokens") or 0
        total["llm_calls"] += calls
        total["cost"] += cost
        total["model"] = model or total["model"]
    return total


def run_cost(conversations: Path, price: tuple[float, float] | None = None) -> float:
    if not conversations.is_dir():
        return 0.0
    return sum(conversation_usage(folder, price)["cost"] for folder in conversations.iterdir())


class Ledger:
    """What every run that names this file has spent, against one cap."""

    def __init__(self, path: Path, cap: float, run: str) -> None:
        self.path = path
        self.cap = cap
        self.run = run
        path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, cost: float) -> float:
        """Write this run's cost so far and return the total of all runs."""
        with self.path.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            raw = handle.read()
            ledger = json.loads(raw) if raw.strip() else {"runs": {}}
            entry = ledger["runs"].setdefault(self.run, {"cost": 0.0})
            # A resumed run adds to what its earlier sessions spent.
            entry["cost"] = max(entry["cost"], cost)
            entry["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            ledger["cap"] = self.cap
            ledger["spent"] = round(sum(r["cost"] for r in ledger["runs"].values()), 6)
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(ledger, indent=2) + "\n")
            return ledger["spent"]

    def spent(self) -> float:
        return self.record(0.0)
