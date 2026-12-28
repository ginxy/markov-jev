"""Zero-dependency HTTP/JSON server and CLI launcher for Markov-JEV Studio."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from markov_jev.gui.session import MarkovJevStudioSession

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    scenario: str = "incident",
) -> tuple[ThreadingHTTPServer, MarkovJevStudioSession]:
    """Create a ThreadingHTTPServer bound to (host, port) backed by MarkovJevStudioSession."""
    session = MarkovJevStudioSession(scenario=scenario)
    index_bytes = STATIC_INDEX_PATH.read_bytes()

    class _StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_bytes)))
                self.end_headers()
                self.wfile.write(index_bytes)
                return

            if path == "/api/state":
                self._send_json(session.get_snapshot())
                return

            if path == "/api/probe_server":
                qs = urllib.parse.parse_qs(parsed.query)
                url = qs.get("url", [None])[0]
                self._send_json(session.probe_backend_server(base_url=url))
                return

            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/step":
                    count = int(body.get("count", 1))
                    self._send_json(session.step(count=count))
                    return
                if path == "/api/config":
                    self._send_json(session.update_config(body))
                    return
                if path == "/api/inject":
                    preset = str(body.get("preset", "novel_cascade"))
                    duration = int(body.get("duration", 4))
                    self._send_json(session.inject_context(preset=preset, duration=duration))
                    return
                if path == "/api/reset":
                    scen = body.get("scenario")
                    self._send_json(session.reset(scenario=scen))
                    return
                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    server = ThreadingHTTPServer((host, port), _StudioHandler)
    return server, session


def launch_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    scenario: str = "incident",
    open_browser: bool = True,
) -> None:
    """Start Markov-JEV Studio server and optionally open the browser."""
    server, _ = create_studio_server(host=host, port=port, scenario=scenario)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"[Markov-JEV Studio] Running on {url} (scenario={scenario})")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Markov-JEV Studio] Shutting down...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Markov-JEV Interactive Studio GUI.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["incident", "nonstationary"],
        default="incident",
        help="Initial interactive scenario",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args = parser.parse_args()
    launch_gui(
        host=args.host,
        port=args.port,
        scenario=args.scenario,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
