#!/usr/bin/env python3
"""Paper-2 scene-retention labelling, batch 2, MULTI-LABELLER (Dec 2026).
Each labeller enters a name; answers are stored per clip per labeller in labels.json
({clip: {name: {q1, q2, ts}}}). The pool is shared: a clip anyone has fully answered is skipped for others.
Run:  python3 serve.py            -> http://localhost:8765 (this computer only)
      python3 serve.py --lan      -> also reachable from other devices on the home network (prints the address)
"""
import http.server, json, os, re, socket, socketserver, sys, tempfile, threading

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "labels.json")
PORT = 8765
LOCK = threading.Lock()


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=HERE, **k)

    def do_GET(self):
        if self.path.startswith("/labels"):
            with LOCK:
                data = json.dumps(load()).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(data); return
        if os.path.basename(self.path.split("?")[0]).startswith("."):   # never serve the blind key
            self.send_error(404); return
        return super().do_GET()

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404); return
        a = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        who = re.sub(r"[^A-Za-z0-9 _-]", "", str(a.get("who", "")))[:40].strip() or "anon"
        clip = re.sub(r"[^a-z0-9]", "", str(a.get("clip", "")))[:8]
        with LOCK:
            d = load()
            e = d.setdefault(clip, {}).setdefault(who, {})
            for q in ("q1", "q2"):
                if a.get(q) in ("same", "partly", "different", "real", "some", "fake"):
                    e[q] = a[q]
            e["ts"] = a.get("ts")
            fd, tmp = tempfile.mkstemp(dir=HERE, suffix=".json")
            with os.fdopen(fd, "w") as f:
                json.dump(d, f, indent=1)
            os.replace(tmp, OUT)
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


lan = "--lan" in sys.argv
socketserver.ThreadingTCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(("0.0.0.0" if lan else "127.0.0.1", PORT), H) as s:
    print(f"Labelling at http://localhost:{PORT}  (answers -> {OUT}); Ctrl+C to stop")
    if lan:
        try:
            ip = socket.gethostbyname(socket.gethostname())
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.connect(("10.255.255.255", 1)); ip = u.getsockname()[0]; u.close()
        except Exception:
            pass
        print(f"Other devices on the same Wi-Fi: http://{ip}:{PORT}")
    s.serve_forever()
