"""Start the Observatory HTTP server for the setup launcher."""

from __future__ import annotations

import argparse
import secrets
import socket
import threading
import webbrowser
from pathlib import Path

from tools.ffn_observatory.server.app import create_server


def available_port(start_port: int) -> int:
    for port in range(start_port, min(start_port + 100, 65536)):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No available loopback port found starting at {start_port}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="build/ffn_observatory")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--empty", action="store_true")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    run_path = root / args.run if args.empty else (root / args.run).resolve()
    run_path = run_path.resolve()
    if not run_path.is_dir() or root not in run_path.parents and run_path != root:
        parser.error("--run must identify a directory inside the repository")
    port = available_port(args.port)
    server = create_server(
        run_path,
        host="127.0.0.1",
        port=port,
        repository_root=root,
        session_token=secrets.token_hex(32),
    )
    url = f"http://127.0.0.1:{port}/#/home"
    print(f"OBSERVATORY_URL={url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server_thread = threading.Thread(target=server.serve_forever, name="observatory-http", daemon=False)
    server_thread.start()
    try:
        server_thread.join()
    except KeyboardInterrupt:
        server.shutdown()
        server_thread.join(timeout=10)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
