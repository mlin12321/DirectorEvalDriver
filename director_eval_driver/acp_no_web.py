"""Stand between the SDK and an ACP agent, and refuse its web tools.

    python acp_no_web.py cursor-agent acp

An agent CLI such as Cursor's carries out web searches and fetches on its
provider's servers, so no firewall around the agent stops them. It does ask
its client for permission first, and the SDK's client approves everything.
This relay passes every message through unchanged, except a permission
request for a web search or fetch: that one it answers itself, with a
refusal, and notes in the file $DIRECTOR_EVAL_WEB_REFUSED.

Standard library only; run as a file, not as a module.
"""

import json
import os
import subprocess
import sys
import threading

WEB_KINDS = ("fetch", "search")
WEB_WORDS = ("web search", "web fetch", "websearch", "webfetch")
lock = threading.Lock()


def is_web(call: dict) -> bool:
    text = f"{call.get('title', '')} {call.get('toolCallId', '')}".lower()
    given = call.get("rawInput") or {}
    if call.get("kind") == "fetch" or any(word in text for word in WEB_WORDS):
        return True
    # A search of the web names a search term or a url; one of the code does not.
    return call.get("kind") == "search" and any(k in given for k in ("searchTerm", "search_term", "url"))


def refusal(message: dict) -> dict:
    options = message["params"].get("options") or []
    reject = next((o for o in options if str(o.get("kind", "")).startswith("reject")), None)
    outcome = (
        {"outcome": "selected", "optionId": reject["optionId"]} if reject else {"outcome": "cancelled"}
    )
    return {"jsonrpc": "2.0", "id": message["id"], "result": {"outcome": outcome}}


def note(call: dict) -> None:
    path = os.environ.get("DIRECTOR_EVAL_WEB_REFUSED")
    if path:
        with lock, open(path, "a") as log:
            log.write(json.dumps({"title": call.get("title"), "kind": call.get("kind"),
                                  "input": call.get("rawInput")}) + "\n")


def main() -> int:
    agent = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def to_agent() -> None:
        for line in sys.stdin.buffer:
            with lock:
                agent.stdin.write(line)
                agent.stdin.flush()
        agent.stdin.close()

    threading.Thread(target=to_agent, daemon=True).start()
    for line in agent.stdout:
        try:
            message = json.loads(line)
        except ValueError:
            message = None
        if (
            isinstance(message, dict)
            and message.get("method") == "session/request_permission"
            and is_web((message.get("params") or {}).get("toolCall") or {})
        ):
            note(message["params"]["toolCall"])
            with lock:
                agent.stdin.write((json.dumps(refusal(message)) + "\n").encode())
                agent.stdin.flush()
            continue
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()
    return agent.wait()


if __name__ == "__main__":
    sys.exit(main())
