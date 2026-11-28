"""An OpenAI-compatible model that plays every agent of an org from a script.

It spends no tokens. ``solo`` has the session's IC write its spec, commit one file and submit;
``split`` has it write its spec and contracts, propose two sub-teams, give each its task
once its Manager approved, and accept what they submit. In both, whoever is
asked to review accepts.

Run it as a process (``python tests/stub_llm.py --mode split --port 8089``) or
start it in a thread with ``serve``.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOP = "Bench"
SUB_TEAMS = {"Alpha": "pkg_alpha", "Beta": "pkg_beta"}


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") for part in content or [] if isinstance(part, dict)
    )


def _calls(messages: list[dict], name: str) -> int:
    return sum(
        call["function"]["name"] == name
        for message in messages
        for call in message.get("tool_calls") or []
    )


def _commit(folder: str, name: str) -> dict:
    command = (
        f"mkdir -p {folder} && echo \"made by {name} at $(date +%s%N)\" > {folder}/{name.lower()}.md"
        f" && git add -A && git -c user.name=stub -c user.email=stub@example.com"
        f" commit -q -m 'Add {name.lower()}.md' && git log --oneline -1"
    )
    return {"tool": "terminal", "args": {"command": command}}


def _spec(name: str) -> dict:
    # A team writes its spec before it works.
    return {"tool": "write_spec", "args": {"command": "create", "file_text": f"# {name}\n"}}


def reply_to(messages: list[dict], mode: str) -> dict:
    """What the agent whose conversation this is does next."""
    texts = [_text(message) for message in messages]
    at = len(messages) - 1
    if messages[at]["role"] == "user" and "has already been delivered" in texts[at]:
        # A message came in the middle of a turn: the SDK points back at it,
        # and it is the one to answer.
        at = next(
            (i for i in range(at - 1, -1, -1) if messages[i]["role"] == "user"), at
        )
    last, text = messages[at], texts[at]
    if "You label the work of software teams" in texts[0]:
        return {"reply": f"Title: {TOP}\nHeadline: Runs a benchmark task."}

    asked = [at for at, body in enumerate(texts) if "Review request." in body]
    if asked:
        waiting = re.findall(r"`review_team` for team (\S+):", texts[asked[-1]])
        if _calls(messages[asked[-1] :], "review_team") < len(waiting):
            team = waiting[_calls(messages[asked[-1] :], "review_team")]
            return {
                "tool": "review_team",
                "args": {"team": team, "decision": "accept", "checked": "The task: done in the diff."},
            }

    for name, folder in SUB_TEAMS.items():
        if any(f"the IC of the team {name!r}" in body for body in texts):
            script = [
                _spec(name),
                _commit(".", name),
                {"tool": "submit_review", "args": {"summary": f"{name} is done."}},
            ]
            done = sum(message["role"] == "tool" for message in messages)
            return script[done] if done < len(script) else {"reply": "Understood."}

    if any("your Manager approved your sub-teams" in body for body in texts):
        given = _calls(messages, "msg_team")
        folders = list(SUB_TEAMS.values())
        if given < len(folders):
            return {
                "tool": "msg_team",
                "args": {"team": folders[given], "text": "Begin."},
            }

    if last["role"] == "user" and "Proposed sub-teams:" in text:
        return {"tool": "approve_teams", "args": {}}

    if any(f"You are the IC of the team {TOP!r}" in body for body in texts):
        if mode == "solo":
            script = [
                _spec(TOP),
                _commit("solo", "Solo"),
                {"tool": "submit_review", "args": {"summary": "Solo is done."}},
            ]
        else:
            script = [
                _spec(TOP),
                {
                    "tool": "write_contracts",
                    "args": {"command": "create", "file_text": "Each team adds one file.\n"},
                },
                {
                    "tool": "propose_teams",
                    "args": {
                        "text": "Two teams can build this side by side.",
                        "teams": [
                            {"name": name, "path": folder, "instruction": "Add a file"}
                            for name, folder in SUB_TEAMS.items()
                        ],
                    },
                },
            ]
        done = sum(message["role"] == "tool" for message in messages)
        if done < len(script):
            return script[done]
    return {"reply": "Understood."}


def _completion(step: dict, model: str, number: int) -> dict:
    message: dict = {"role": "assistant", "content": step.get("reply")}
    finish = "stop"
    if "tool" in step:
        message["tool_calls"] = [
            {
                "id": f"call_{number}",
                "type": "function",
                "function": {"name": step["tool"], "arguments": json.dumps(step["args"])},
            }
        ]
        finish = "tool_calls"
    return {
        "id": f"chatcmpl-{number}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _stream(completion: dict) -> bytes:
    choice = completion["choices"][0]
    delta = dict(choice["message"])
    if "tool_calls" in delta:
        delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(delta["tool_calls"])]
    chunks = [
        {
            **completion,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        },
        {
            **completion,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
        },
    ]
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def serve(mode: str, port: int = 0, log: Path | None = None) -> ThreadingHTTPServer:
    """Start the model in a thread; ``server_address[1]`` is its port."""
    count = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            body = {"object": "list", "data": [{"id": "stub", "object": "model"}]}
            self._send(json.dumps(body).encode(), "application/json")

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            request = json.loads(self.rfile.read(length) or b"{}")
            step = reply_to(request.get("messages") or [], mode)
            with lock:
                count["n"] += 1
                number = count["n"]
                if log is not None:
                    with log.open("a") as handle:
                        handle.write(json.dumps({"n": number, "step": step, "request": request}) + "\n")
            completion = _completion(step, str(request.get("model", "stub")), number)
            if request.get("stream"):
                self._send(_stream(completion), "text/event-stream")
            else:
                self._send(json.dumps(completion).encode(), "application/json")

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["solo", "split"], default="solo")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    serve(args.mode, args.port, args.log)
    print(f"stub model ({args.mode}) on http://127.0.0.1:{args.port}/v1", flush=True)
    threading.Event().wait()
