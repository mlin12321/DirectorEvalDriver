"""Keep what a run recorded, in a folder meant to last.

    python -m director_eval_driver.traces OUT DEST

A run's `--out` folder also holds the server's working state (checkouts of the
repository per agent), which is large and of no use afterwards. This copies
the record of the run and leaves that behind:

    result.json, team_usage.json      the outcome, and what the org did
    driver.log, session_trace.jsonl   the run as the driver saw it
    server.log                        the director server's log
    net_refused.log, web_refused.log  what the agents were refused
    task.md, rules.md, queue_sessions.json
    state/director.json               the org as it ended
    state/conversations/<id>/         every agent's events, one file each
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

FILES = (
    "result.json", "team_usage.json", "driver.log", "session_trace.jsonl", "server.log",
    "net_refused.log", "web_refused.log", "task.md", "rules.md", "queue_sessions.json",
)  # fmt: skip


def save(out: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (out / name).is_file():
            shutil.copy2(out / name, dest / name)
    state = out / "state"
    if (state / "director.json").is_file():
        (dest / "state").mkdir(exist_ok=True)
        shutil.copy2(state / "director.json", dest / "state" / "director.json")
    if (state / "conversations").is_dir():
        shutil.copytree(
            state / "conversations", dest / "state" / "conversations",
            dirs_exist_ok=True, ignore=shutil.ignore_patterns("workspace", "worktrees"),
        )
    return dest


if __name__ == "__main__":
    print(save(Path(sys.argv[1]), Path(sys.argv[2])))
