"""Loopback-only HTTP host for the Cluedo dashboard; no web dependencies."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import json
import socket
import threading
import webbrowser

from .belief import InconsistentKnowledge, SearchLimit
from .dashboard import Dashboard

WEB = Path(__file__).with_name("web")


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        # Windows SO_REUSEADDR can otherwise share another application's port.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(checkpoint="models/cluedo_ppo.pt", port=8765, particles=192):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def respond(self, status, data, mime="application/json; charset=utf-8"):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8") if not isinstance(data, bytes) else data
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlsplit(self.path)
            static = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                      "/style.css": ("style.css", "text/css")}
            if parsed.path in static:
                name, mime = static[parsed.path]
                return self.respond(200, (WEB / name).read_bytes(), mime + "; charset=utf-8")
            with app.lock:
                if parsed.path == "/api/config":
                    return self.respond(200, app.config())
                if parsed.path == "/api/state":
                    mode = parse_qs(parsed.query).get("mode", ["sim"])[0]
                    if mode not in ("sim", "assistant"):
                        return self.respond(400, {"error": "Geçersiz mod."})
                    return self.respond(200, app.state(mode))
            self.respond(404, {"error": "Bulunamadı."})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                return self.respond(403, {"error": "Farklı bir kaynaktan işlem kabul edilmiyor."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("İstek en fazla 1 MB olabilir.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Bir JSON nesnesi gerekli.")
                with app.lock:
                    result = app.mutate(urlsplit(self.path).path, data)
                self.respond(200, result)
            except InconsistentKnowledge:
                self.respond(400, {"error": "Bu olay mevcut el veya önceki cevaplarla çelişiyor. Oyuncu sırasını, cevaplayanı ve kartı kontrol et. Önceki kayıt korundu."})
            except SearchLimit:
                self.respond(422, {"error": "Bu kayıt için çıkarım arama sınırına ulaştı. Önceki kaydı ve oyuncu sırasını kontrol et."})
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {"error": str(exc)})

    server = LocalServer(("127.0.0.1", port), Handler)
    try:
        app = Dashboard(checkpoint, particles)
    except BaseException:
        server.server_close()
        raise
    server.app = app
    return server


def serve(checkpoint="models/cluedo_ppo.pt", port=8765, particles=192, open_browser=True):
    for candidate in range(port, min(port + 10, 65536)):
        try:
            server = make_server(checkpoint, candidate, particles)
            break
        except OSError as exc:
            if exc.errno not in (98, 10048, 10013):
                raise
    else:
        raise OSError("Seçilen port ve sonraki 9 port kullanımda; --port ile başka bir port seç.")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Cluedo Lab: {url} | Model: {checkpoint}\nDurdurmak için Ctrl+C.", flush=True)
    if open_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
