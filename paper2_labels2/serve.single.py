#!/usr/bin/env python3
"""Paper-2 scene-retention labelling (Dec 2026). Serves index.html + clips; POST /save stores labels.json.
Run:  python3 ~/ARRWM/paper2_labels/serve.py   then open http://localhost:8765
"""
import http.server, json, os, socketserver, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "labels.json")
PORT = 8765


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=HERE, **k)

    def do_GET(self):
        if self.path == "/labels":
            data = open(OUT, "rb").read() if os.path.exists(OUT) else b"{}"
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(data); return
        return super().do_GET()

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404); return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        labels = json.loads(body)
        fd, tmp = tempfile.mkstemp(dir=HERE, suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(labels, f, indent=1)
        os.replace(tmp, OUT)
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("127.0.0.1", PORT), H) as s:
    print(f"Labelling at http://localhost:{PORT}  (answers saved to {OUT}); Ctrl+C to stop")
    s.serve_forever()
