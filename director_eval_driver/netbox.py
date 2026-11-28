"""Run the whole evaluation with no network except a list of hosts.

The driver starts itself again inside a bubblewrap sandbox that has no
network at all (`--unshare-net`), so nothing an agent starts can reach
outside, whatever it tries. The one way out is a proxy:

    inside:  127.0.0.1:<port>  --(Forwarder)-->  a unix socket
    outside: the unix socket   --(AllowProxy)--> the allowed hosts only

Programs inside are pointed at it through the usual HTTPS_PROXY variables.
The proxy answers CONNECT for an allowed host and refuses everything else,
and writes each refusal to a log, which shows what was tried.
"""

from __future__ import annotations

import os
import select
import shutil
import socket
import sys
import tempfile
import threading
from pathlib import Path

INSIDE = "DIRECTOR_EVAL_NET_SOCKET"  # set for the driver that runs inside


def _pump(a: socket.socket, b: socket.socket) -> None:
    try:
        while True:
            ready, _, _ = select.select([a, b], [], [], 600)
            if not ready:
                return
            for source in ready:
                data = source.recv(65536)
                if not data:
                    return
                (b if source is a else a).sendall(data)
    except OSError:
        pass
    finally:
        a.close()
        b.close()


class AllowProxy:
    """A CONNECT proxy on a unix socket that lets through the allowed hosts."""

    def __init__(self, path: Path, allowed: list[str], log: Path):
        self.allowed = [host.lower().lstrip(".") for host in allowed if host]
        self.log = log
        self.lock = threading.Lock()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(path))
        self.listener.listen(256)
        threading.Thread(target=self._accept, daemon=True).start()

    def permits(self, host: str) -> bool:
        host = host.lower().rstrip(".")
        return any(host == allowed or host.endswith("." + allowed) for allowed in self.allowed)

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        try:
            client.settimeout(30)
            head = b""
            while b"\r\n\r\n" not in head and len(head) < 65536:
                chunk = client.recv(4096)
                if not chunk:
                    break
                head += chunk
            words = head.split(b"\r\n", 1)[0].decode("latin-1").split()
            method, target = (words + ["", ""])[:2]
            if method.upper() == "CONNECT":
                host, _, port = target.rpartition(":")
            else:  # a plain http request: refused, but its host is logged
                host, port = target.split("://", 1)[-1].split("/", 1)[0].split(":")[0], "80"
            if method.upper() != "CONNECT" or not self.permits(host):
                with self.lock, self.log.open("a") as log:
                    log.write(f"{method} {target}\n")
                client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                client.close()
                return
            upstream = socket.create_connection((host, int(port or 443)), timeout=30)
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            client.settimeout(None)
            upstream.settimeout(None)
            _pump(client, upstream)
        except (OSError, ValueError):
            client.close()


class Forwarder:
    """Inside the sandbox: a local port that leads to the proxy's socket."""

    def __init__(self, path: str, port: int = 0):
        self.path = path
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", port))
        self.listener.listen(256)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self.listener.accept()
                out = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                out.connect(self.path)
            except OSError:
                continue
            threading.Thread(target=_pump, args=(client, out), daemon=True).start()


def use_proxy_inside() -> None:
    """In the sandboxed driver: point every program at the way out."""
    port = Forwarder(os.environ[INSIDE]).port
    proxy = f"http://127.0.0.1:{port}"
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        os.environ[name] = os.environ[name.lower()] = proxy
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"


def run_boxed(allowed: list[str], overlays: list[str], out: Path) -> int:
    """Start this same command again with no network but the allowed hosts.

    `overlays` are `FILE=PATH` pairs: inside, FILE is seen at PATH (for an
    agent's settings that must differ in the run, without touching the real
    ones)."""
    import subprocess

    if not shutil.which("bwrap"):
        raise SystemExit("--net-allow needs bubblewrap (bwrap) on this machine")
    out.mkdir(parents=True, exist_ok=True)
    # A unix socket's path must be short, so it does not go under `out`.
    path = Path(tempfile.mkdtemp(prefix="dnet")) / "s"
    AllowProxy(path, allowed, out / "net_refused.log")
    command = ["bwrap", "--unshare-net", "--dev-bind", "/", "/", "--die-with-parent"]
    for pair in overlays:
        source, _, target = pair.partition("=")
        command += ["--bind", str(Path(source).resolve()), str(Path(target).expanduser())]
    command += ["--setenv", INSIDE, str(path.resolve()), sys.executable, "-m", "director_eval_driver", *sys.argv[1:]]
    try:
        return subprocess.run(command).returncode
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """The two halves alone, for a container that was started with no network:

        outside:  python -m director_eval_driver.netbox serve SOCKET --allow HOSTS --log FILE
        inside:   python -m director_eval_driver.netbox forward SOCKET --port 3128

    The socket's folder is mounted into the container. The driver inside
    needs no `forward`: with `--net-allow` and $DIRECTOR_EVAL_NET_SOCKET set
    it uses the socket itself.
    """
    import argparse
    import time

    parser = argparse.ArgumentParser(prog="director_eval_driver.netbox", description=main.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["serve", "forward"])
    parser.add_argument("socket")
    parser.add_argument("--allow", default="", help="serve: hosts let through, comma-separated")
    parser.add_argument("--log", default="net_refused.log", help="serve: where refusals are written")
    parser.add_argument("--port", type=int, default=0, help="forward: the local port to listen on")
    args = parser.parse_args(argv)
    if args.side == "serve":
        path = Path(args.socket)
        path.unlink(missing_ok=True)
        AllowProxy(path, [host.strip() for host in args.allow.split(",")], Path(args.log))
        os.chmod(path, 0o777)  # the user inside the container is another one
    else:
        print(Forwarder(args.socket, args.port).port, flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    raise SystemExit(main())
