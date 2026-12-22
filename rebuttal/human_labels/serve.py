#!/usr/bin/env python3
"""Local server for the motion-labelling page (stdlib only).

    python3 serve.py            # then open http://localhost:8765/

GET  /                    label.html
GET  /api/clips           [{"clip": "clip_001", "labelled": true, "skipped": false}, ...] (blind order)
GET  /clips/<id>.mp4      the clip (HTTP Range supported so the video can seek)
GET  /api/label/<id>      saved label JSON (404 if none)
POST /api/label/<id>      save label JSON to labels/<id>.json (atomic write; the old file is
                          kept as labels/.history/<id>.<time>.json)
GET  /reaction            reaction.html (reaction-time test for calibrating label timing)
POST /api/reaction        save a reaction-test result to labels/reaction/reaction_<time>.json
GET  /api/reaction/latest the most recent reaction-test summary (404 if none)
Only clip ids in clips/clips.json are accepted; manifest.csv (sensor summaries) is never served.
"""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS, LABELS = HERE / "clips", HERE / "labels"
REACT = LABELS / "reaction"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
ID = re.compile(r"^clip_\d{3}$")


def clip_ids():
    return json.loads((CLIPS / "clips.json").read_text())


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        if "/api/label" in (a[0] if a else "") and self.command == "POST":
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def _send(self, code, body=b"", ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/label.html"):
            return self._send(200, (HERE / "label.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/clips":
            out = []
            for c in clip_ids():
                p = LABELS / f"{c}.json"
                skipped = reviewed = rated = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text())
                        skipped = bool(d.get("skipped"))
                        reviewed = skipped or bool(d.get("reviewed", True))  # files from before review existed count as done
                        rated = any(v is not None for ax in (d.get("magnitude_ratings") or {}).values() for v in ax.values())
                    except ValueError:
                        pass
                out.append(dict(clip=c, labelled=p.exists(), skipped=skipped, reviewed=reviewed, rated=rated))
            return self._json(out)
        if path == "/reaction":
            return self._send(200, (HERE / "reaction.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/reaction/latest":
            fs = sorted(REACT.glob("reaction_*.json")) if REACT.exists() else []
            if not fs:
                return self._json({"error": "none"}, 404)
            d = json.loads(fs[-1].read_text())
            return self._json(dict(file=fs[-1].name, **d.get("summary", {})))
        m = re.match(r"^/api/label/(clip_\d{3})$", path)
        if m:
            p = LABELS / f"{m.group(1)}.json"
            return self._send(200, p.read_bytes()) if p.exists() else self._json({"error": "none"}, 404)
        m = re.match(r"^/clips/(clip_\d{3})\.mp4$", path)
        if m and m.group(1) in clip_ids():
            return self._video(CLIPS / f"{m.group(1)}.mp4")
        return self._json({"error": "not found"}, 404)

    def _video(self, p):
        size = p.stat().st_size
        rng = self.headers.get("Range")
        lo, hi, code = 0, size - 1, 200
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    lo = int(m.group(1)); hi = int(m.group(2)) if m.group(2) else size - 1
                else:
                    lo = size - int(m.group(2))
                hi = min(hi, size - 1)
                code = 206
        n = hi - lo + 1
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        if code == 206:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(p, "rb") as f:
            f.seek(lo)
            left = n
            try:
                while left > 0:
                    b = f.read(min(1 << 20, left))
                    if not b:
                        break
                    self.wfile.write(b); left -= len(b)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if self.path == "/api/reaction":
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                assert isinstance(data, dict) and data.get("test") == "reaction_v1"
            except Exception as e:
                return self._json({"error": f"bad body: {e}"}, 400)
            REACT.mkdir(parents=True, exist_ok=True)
            p = REACT / f"reaction_{time.strftime('%Y%m%d-%H%M%S')}.json"
            data["server_saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, p)
            return self._json({"ok": True, "path": str(p)})
        m = re.match(r"^/api/label/(clip_\d{3})$", self.path)
        if not m or m.group(1) not in clip_ids():
            return self._json({"error": "bad clip"}, 400)
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n))
            assert isinstance(data, dict) and data.get("clip") == m.group(1)
        except Exception as e:
            return self._json({"error": f"bad body: {e}"}, 400)
        LABELS.mkdir(exist_ok=True)
        p = LABELS / f"{m.group(1)}.json"
        if p.exists():
            hist = LABELS / ".history"; hist.mkdir(exist_ok=True)
            os.replace(p, hist / f"{m.group(1)}.{time.strftime('%Y%m%d-%H%M%S')}.json")
        data["server_saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, p)
        return self._json({"ok": True, "path": str(p)})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Labelling tool: open http://localhost:{PORT}/   reaction test: http://localhost:{PORT}/reaction"
          f"   (Ctrl+C to stop)\nLabels -> {LABELS}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
