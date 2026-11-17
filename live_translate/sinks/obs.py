"""Subtitles as a local web page, for an OBS "Browser" source (or any browser).

    http://127.0.0.1:<port>/            the page (transparent background)
    http://127.0.0.1:<port>/?size=48    bigger text
    /events                             server-sent events with the lines
    /state                              the current lines as JSON

Listens on localhost only. The page shows the same two lines as the window
(SubtitleLines), drafts dimmed, and clears itself after a quiet period.
"""
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..events import Subtitle
from ..ui.lines import CLEAR_AFTER_S, SubtitleLines, display_text

DEFAULT_PORT = 8765
KEEPALIVE_S = 15.0

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>live-translate</title>
<style>
  html, body { margin: 0; background: transparent; overflow: hidden; }
  #lines { position: fixed; left: 0; right: 0; bottom: 4vh; text-align: center;
           font: 700 var(--size, 36px)/1.25 "Segoe UI", system-ui, sans-serif; }
  .line { color: #fff; padding: 0 4vw; margin-top: .2em;
          text-shadow: 0 0 4px #000, 0 0 4px #000, 2px 2px 3px #000; }
  .line.old { color: #ddd; font-size: .85em; }
  .line.draft { color: #b8bcc2; }
</style></head>
<body><div id="lines"></div>
<script>
  const size = new URLSearchParams(location.search).get("size");
  if (size) document.documentElement.style.setProperty("--size", size + "px");
  const box = document.getElementById("lines");
  let timer = null;
  function render(state) {
    box.replaceChildren(...state.lines.filter(l => l).map(l => {
      const div = document.createElement("div");
      div.className = "line" + (l.newest ? "" : " old") + (l.final ? "" : " draft");
      div.textContent = l.text;
      return div;
    }));
    clearTimeout(timer);
    timer = setTimeout(() => box.replaceChildren(), CLEAR_MS);
  }
  const events = new EventSource("/events");
  events.onmessage = e => render(JSON.parse(e.data));
</script></body></html>
""".replace("CLEAR_MS", str(int(CLEAR_AFTER_S * 1000)))


class _ExclusiveServer(ThreadingHTTPServer):
    """A port in use must be an error. On Windows, SO_REUSEADDR (which
    http.server sets) would let a second instance silently share the port."""
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class ObsServer:
    name = "obs"

    def __init__(self, port: int = DEFAULT_PORT, host: str = "127.0.0.1"):
        self._lines = SubtitleLines(2, clear_after_s=float("inf"))  # the page clears itself
        self._cond = threading.Condition()
        self._version = 0
        self._closed = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/":
                    self._send(200, "text/html; charset=utf-8", PAGE.encode())
                elif path == "/state":
                    self._send(200, "application/json", json.dumps(server.state()).encode())
                elif path == "/events":
                    server._stream(self)
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, content_type, body):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        # Bind now, so a busy port fails before models load.
        self._http = _ExclusiveServer((host, port), Handler)
        self._http.daemon_threads = True
        self.port = self._http.server_address[1]
        self.url = f"http://{host}:{self.port}/"
        self._thread: threading.Thread | None = None

    # --- sink ---------------------------------------------------------------

    def start(self, origin: float) -> None:
        self._thread = threading.Thread(target=self._http.serve_forever, name="OBS page", daemon=True)
        self._thread.start()
        print(f"[obs] browser source: {self.url}")

    def show(self, subtitle: Subtitle) -> None:
        with self._cond:
            if self._lines.accept(subtitle):
                self._version += 1
                self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            if self._lines.clear():
                self._version += 1
                self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._http.shutdown()
        self._http.server_close()

    # --- page ---------------------------------------------------------------

    def state(self) -> dict:
        with self._cond:
            shown = self._lines.shown()
        return {"lines": [None if s is None else
                          {"text": display_text(s), "final": s.phrase.is_final and s.text is not None,
                           "newest": i == len(shown) - 1}
                          for i, s in enumerate(shown)]}

    def _stream(self, handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        seen = -1
        try:
            while True:
                with self._cond:
                    if seen == self._version and not self._closed:
                        self._cond.wait(KEEPALIVE_S)
                    if self._closed:
                        return
                    changed, seen = seen != self._version, self._version
                if changed:
                    payload = json.dumps(self.state(), ensure_ascii=False)
                    handler.wfile.write(f"data: {payload}\n\n".encode())
                else:
                    handler.wfile.write(b": keepalive\n\n")
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # the page was closed
