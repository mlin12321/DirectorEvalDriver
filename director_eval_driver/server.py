"""Start and stop one director server over a state directory of its own.

The director keeps one org per server state, so every benchmark task gets a
fresh state directory and a server of its own on a free port.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def sdk_commit(sdk: Path) -> str:
    """The commit of the SDK checkout the server runs from, or "" for a copy
    that is no git checkout (as in a task container)."""
    marker = sdk / ".director-eval-commit"
    if marker.exists():
        return marker.read_text().strip()
    done = subprocess.run(
        ["git", "-C", str(sdk), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def server_command(sdk: Path) -> list[str]:
    installed = sdk / ".venv" / "bin" / "agent-server"
    if installed.exists():
        return [str(installed)]
    return ["uv", "run", "--project", str(sdk), "agent-server"]


class Server:
    """A director server whose conversations, worktrees and org record all
    live under ``state``, so that keeping ``state`` keeps the whole run."""

    def __init__(
        self, sdk: Path, state: Path, repo: Path, log: Path, max_concurrent_runs: int = 10
    ) -> None:
        self.max_concurrent_runs = max_concurrent_runs
        self.sdk = sdk
        self.state = state
        self.repo = repo
        self.log = log
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen | None = None

    @property
    def conversations(self) -> Path:
        return self.state / "conversations"

    def start(self, timeout: float = 180) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        config = self.state / "config.json"
        config.write_text(
            json.dumps(
                {
                    "session_api_keys": [],
                    "conversations_path": str(self.conversations),
                    "workspace_path": str(self.repo),
                    "bash_events_dir": str(self.state / "bash-events"),
                    "conversation_worktree_root": str(self.state / "worktrees"),
                    "max_concurrent_runs": self.max_concurrent_runs,
                }
            )
        )
        # Nothing of the shell's own server settings reaches this server:
        # they would move its worktrees or its repository elsewhere.
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("OH_") and name != "SESSION_API_KEY"
        }
        env.update(
            OPENHANDS_AGENT_SERVER_CONFIG_PATH=str(config),
            OH_PERSISTENCE_DIR=str(self.state / ".openhands"),
            OH_DIRECTOR_SERVER_URL=self.url,
            # LiteLLM otherwise fetches its price list from GitHub at import,
            # and where that is refused (a locked network) its retry thread
            # can crash the import. The copy it ships with is enough.
            LITELLM_LOCAL_MODEL_COST_MAP="True",
        )
        command = [*server_command(self.sdk), "--host", "127.0.0.1", "--port", str(self.port)]
        self.process = subprocess.Popen(
            command,
            cwd=self.state,
            env=env,
            stdout=self.log.open("ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"The director server exited at start; see {self.log}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                time.sleep(0.3)
        self.stop()
        raise RuntimeError(f"The director server did not come up; see {self.log}")

    def stop(self) -> None:
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        # Its own process group: the agents' terminals go with it.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
