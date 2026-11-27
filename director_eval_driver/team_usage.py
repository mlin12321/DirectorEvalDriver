"""Whether and how an org used its teams in one run.

Read from what the run leaves behind: every agent's conversation events and
usage in the server's kept state, the final session, and the org's history
and message threads. Nothing in the director is changed for it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from director_eval_driver.budget import conversation_usage

# The director's own tools, and what calling each one means for teamwork.
TEAM_TOOLS = {
    "propose_teams": "split",
    "approve_teams": "split",
    "decline_teams": "split",
    "msg_team": "delegate",
    "stop_team": "delegate",
    "prune_team": "delegate",
    "settle_teams": "delegate",
    "hand_over": "delegate",
    "msg_manager": "talk",
    "msg_ic": "talk",
    "send_document": "talk",
    "raise_escalation": "escalate",
    "resolve_escalation": "escalate",
    "submit_review": "review",
    "review_team": "review",
    "read_team_context": "context",
    "write_spec": "document",
    "write_contracts": "document",
    "report": "document",
}


_URL = re.compile(r"https?://([A-Za-z0-9.-]+)")
_LOCAL = ("127.0.0.1", "localhost", "0.0.0.0")


def web_lookups(folder: Path) -> list[str]:
    """What an agent that runs its own tools looked up outside the machine:
    its web searches and fetches, and the hosts its commands named. A
    benchmark's answer is often one search away, so a result with lookups is
    to be read with them."""
    found: dict[str, None] = {}
    seen: set[str] = set()
    for file in sorted((folder / "events").glob("*.json")):
        try:
            event = json.loads(file.read_text())
        except (OSError, ValueError):
            continue
        if event.get("kind") != "ACPToolCallEvent" or event.get("tool_call_id") in seen:
            continue
        given = event.get("raw_input") or {}
        kind = event.get("tool_kind")
        if kind == "fetch" and given.get("url"):
            found[f"fetch {given['url']}"] = None
        elif kind == "search" and given.get("searchTerm"):
            found[f"search {given['searchTerm']}"] = None
        elif kind == "execute":
            for host in _URL.findall(str(given.get("command", ""))):
                if host not in _LOCAL:
                    found[f"command {host}"] = None
        else:
            continue
        seen.add(event.get("tool_call_id"))
    return list(found)


def _tool_calls(folder: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    acp: dict[str, str] = {}
    for file in sorted((folder / "events").glob("*.json")):
        try:
            event = json.loads(file.read_text())
        except (OSError, ValueError):
            continue
        if event.get("kind") == "ActionEvent" and event.get("tool_name"):
            counts[event["tool_name"]] = counts.get(event["tool_name"], 0) + 1
        elif event.get("kind") == "ACPToolCallEvent":
            # An agent that runs its own tools (Cursor, Claude Code): one event
            # per change of a call's state, and the director's tools by name.
            acp[event.get("tool_call_id")] = (
                (event.get("raw_input") or {}).get("toolName")
                if str(event.get("title", "")).startswith("director:")
                else f"own:{event.get('tool_kind') or 'other'}"
            ) or str(event.get("title", "")).split(":", 1)[-1].strip()
    for name in acp.values():
        counts[name] = counts.get(name, 0) + 1
    return counts


def _add(total: dict[str, int], more: dict[str, int]) -> None:
    for name, count in more.items():
        total[name] = total.get(name, 0) + count


def team_usage(api, session: dict, conversations: Path, price=None) -> dict:
    places = session.get("teams") or []
    seat = {}  # conversation id (hex) -> where that agent sits
    for place in places:
        for agent in place.get("agents") or []:
            if agent.get("conversation_id"):
                seat[agent["conversation_id"].replace("-", "")] = (place, agent)

    opened_at = session.get("team_id")
    by_id = {place["id"]: place for place in places}

    def level(place: dict) -> int:
        """Levels below the place the session was opened at."""
        depth, at = 0, place
        while at.get("parent_id") in by_id and not by_id[at["parent_id"]].get("division_lead"):
            depth, at = depth + 1, by_id[at["parent_id"]]
        return depth

    agents, tools, by_role = [], {}, {}
    totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "llm_calls": 0, "cost": 0.0}
    estimated = False
    looked_up: list[str] = []
    folders = sorted(conversations.iterdir()) if conversations.is_dir() else []
    for folder in folders:
        if not (folder / "base_state.json").exists():
            continue
        calls = _tool_calls(folder)
        looked_up += web_lookups(folder)
        used = conversation_usage(folder, price)
        place, agent = seat.get(folder.name, ({}, {}))
        if place.get("division_lead"):
            role = f"division-lead-{agent.get('role', '?')}"
        elif place:
            role = ("session-" if place.get("team_id") == opened_at else "sub-team-") + agent.get("role", "?")
        else:
            # Its team was removed, or it is one of the director's own helpers.
            role = "unseated"
        _add(tools, calls)
        _add(by_role.setdefault(role, {}), calls)
        for key in totals:
            totals[key] += used[key]
        estimated = estimated or used["estimated"]
        agents.append(
            {
                "conversation_id": folder.name,
                "place": place.get("id"),
                "team": place.get("title"),
                "role": role,
                "model": used["model"],
                "tool_calls": calls,
                "team_tool_calls": {n: c for n, c in calls.items() if n in TEAM_TOOLS},
                **{key: used[key] for key in totals},
            }
        )

    sub_teams = [
        {
            "place": place["id"],
            "team": place.get("title"),
            "path": (place.get("boundary") or {}).get("path"),
            "level": level(place),
            "isolation": place.get("isolation"),
            "status": place.get("status"),
            "review": (place.get("review") or {}).get("state"),
            "review_rounds": (place.get("review") or {}).get("round"),
        }
        for place in places
        if place.get("agents") and not place.get("division_lead") and place.get("team_id") != opened_at
    ]
    never_started = [
        place["id"]
        for place in places
        if not place.get("agents") and not place.get("division_lead")
    ]

    history, threads = [], {}
    if api is not None:
        status, body = api.call("GET", "/api/director/org/history?limit=500")
        if status == 200 and isinstance(body, dict):
            history = body.get("events") or []
        for place in places:
            status, body = api.call("GET", f"/api/director/org/nodes/{place['id']}/messages")
            if status == 200 and isinstance(body, list) and body:
                threads[place["id"]] = body
    events: dict[str, int] = {}
    for event in history:
        events[event.get("kind", "?")] = events.get(event.get("kind", "?"), 0) + 1

    by_purpose: dict[str, int] = {}
    for name, count in tools.items():
        if name in TEAM_TOOLS:
            by_purpose[TEAM_TOOLS[name]] = by_purpose.get(TEAM_TOOLS[name], 0) + count
    reviews = [
        {"place": p["id"], "state": p["review"]["state"], "rounds": p["review"].get("round"),
         "findings": len(p["review"].get("findings") or [])}
        for p in places if p.get("review")
    ]
    return {
        # The verdict: a sub-team was given a task and ran agents of its own.
        "used_teams": bool(sub_teams),
        # Searches, fetches and outside hosts named in commands, by any agent.
        "web_lookups": looked_up,
        "summary": {
            "agents": len(agents),
            "sub_teams_started": len(sub_teams),
            "sub_teams_never_started": len(never_started),
            "deepest_level": max((team["level"] for team in sub_teams), default=0),
            "proposals": tools.get("propose_teams", 0),
            "approvals": tools.get("approve_teams", 0),
            "declines": tools.get("decline_teams", 0),
            "tasks_given_to_teams": tools.get("msg_team", 0),
            "messages_up_or_down": tools.get("msg_manager", 0) + tools.get("msg_ic", 0),
            "escalations_raised": tools.get("raise_escalation", 0),
            "reviews_asked": tools.get("submit_review", 0),
            "reviews_given": tools.get("review_team", 0),
            "sent_back": sum(max((r["rounds"] or 1) - 1, 0) for r in reviews),
            "team_tool_calls": sum(c for n, c in tools.items() if n in TEAM_TOOLS),
            "other_tool_calls": sum(c for n, c in tools.items() if n not in TEAM_TOOLS),
        },
        "team_tool_calls_by_purpose": by_purpose,
        "tool_calls": dict(sorted(tools.items())),
        "tool_calls_by_role": by_role,
        "sub_teams": sub_teams,
        "sub_teams_never_started": never_started,
        "reviews": reviews,
        # "estimated": the agents reported no usage, so tokens and cost are
        # worked out from the text of their events.
        "usage": {**totals, "cost": round(totals["cost"], 6), "estimated": estimated},
        "agents": agents,
        "org_events": events,
        "org_history": history,
        "message_threads": threads,
    }
