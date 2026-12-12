"""Basit HTTP sunucusu: /mobile (telefon) ve /desktop (PC) arayüzleri + JSON API."""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from config import SCHEMA

WEB_DIR = Path(__file__).parent / "webui"
MOBILE_RE = re.compile(r"Android|iPhone|iPad|iPod|Mobile", re.I)
CTYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


def make_handler(hub, token: str | None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _auth(self) -> bool:
            if not token:
                return True
            got = self.headers.get("X-Token") or ""
            if "?" in self.path:
                q = dict(p.split("=", 1) for p in self.path.split("?", 1)[1].split("&") if "=" in p)
                got = got or q.get("token", "")
            return got == token

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, name: str):
            p = (WEB_DIR / name).resolve()
            if WEB_DIR.resolve() not in p.parents or not p.is_file():
                self.send_error(404)
                return
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", CTYPES.get(p.suffix, "application/octet-stream"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                ua = self.headers.get("User-Agent", "")
                self.send_response(302)
                q = ("?" + self.path.split("?", 1)[1]) if "?" in self.path else ""
                self.send_header("Location", ("/mobile" if MOBILE_RE.search(ua) else "/desktop") + q)
                self.end_headers()
                return
            if path in ("/mobile", "/desktop"):
                return self._file(path[1:] + ".html")
            if path.startswith("/static/"):
                return self._file(path[len("/static/"):])
            if not self._auth():
                return self._json({"error": "token gerekli"}, 401)
            if path == "/api/state":
                return self._json(hub.snapshot())
            if path == "/api/schema":
                return self._json(SCHEMA)
            if path == "/api/models":
                return self._json(hub.list_models())
            if path == "/api/view":
                q = dict(x.split("=", 1) for x in (self.path.split("?", 1)[1].split("&") if "?" in self.path else []) if "=" in x)
                try:
                    eid = int(q["env"]) if q.get("env") else None
                except ValueError:
                    eid = None
                return self._json(hub.view(eid) or {"none": True})
            self.send_error(404)

        def do_POST(self):
            if not self._auth():
                return self._json({"error": "token gerekli"}, 401)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "geçersiz JSON"}, 400)
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/config":
                    restart = hub.cfg.update_from(data)
                    for k in restart:
                        if k not in hub.pending_restart:
                            hub.pending_restart.append(k)
                    if restart:
                        hub.log("Yeni model gerektiren ayar değişti: " + ", ".join(restart))
                    return self._json({"ok": True, "restart": restart, "cfg": dict(hub.cfg)})
                if path == "/api/control":
                    cmd = data.get("cmd")
                    if cmd in ("train", "eval", "pause"):
                        hub.mode = cmd
                        hub.log({"train": "Mod: EĞİTİM", "eval": "Mod: DEĞERLENDİRME (öğrenme yok, deterministik)",
                                 "pause": "Mod: DURAKLATILDI"}[cmd])
                        return self._json({"ok": True})
                    if cmd == "save":
                        return self._json({"ok": True, "file": hub.save_model(data.get("name") or "model")})
                    if cmd == "load":
                        hub.load_model(data["name"])
                        return self._json({"ok": True})
                    if cmd == "new_model":
                        hub.new_model()
                        return self._json({"ok": True})
                    if cmd == "delete_model":
                        return self._json({"ok": True, "name": hub.delete_model(data.get("name") or "")})
                    if cmd == "save_profile":
                        m = int(data.get("mode", 0))
                        return self._json({"ok": True, "name": hub.save_profile(m)})
                    if cmd == "load_profile":
                        m = int(data.get("mode", 0))
                        return self._json({"ok": True, "name": hub.load_profile(m)})
                    if cmd == "delete_profile":
                        m = int(data.get("mode", 0))
                        return self._json({"ok": True, "name": hub.delete_profile(m)})
                    if cmd == "reset_defaults":
                        before = {k: hub.cfg.get(k) for k in ("algo", "hidden", "conv_ch", "frame_stack", "n_step", "buffer_size")}
                        hub.cfg.reset()
                        restart = [k for k, v in before.items() if hub.cfg.get(k) != v]
                        for k in restart:
                            if k not in hub.pending_restart:
                                hub.pending_restart.append(k)
                        hub.log("Ayarlar varsayılana döndü" + (" (yeni model gerekir: " + ", ".join(restart) + ")" if restart else ""))
                        return self._json({"ok": True, "restart": restart})
                    return self._json({"error": "bilinmeyen komut"}, 400)
            except Exception as e:
                return self._json({"error": str(e)}, 400)
            self.send_error(404)

    return H


def serve_web(hub, host: str, port: int, token: str | None):
    srv = ThreadingHTTPServer((host, port), make_handler(hub, token))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
