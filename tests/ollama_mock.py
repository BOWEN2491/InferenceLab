from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, sys, time
root = Path(sys.argv[1])
model = 'qwen3.5:4b-q4_K_M'

if len(sys.argv) > 2:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from inferencelab.gate import OllamaGate
    from inferencelab.schema import GateRefused
    from http.client import HTTPConnection

    gate = OllamaGate(sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    try:
        gate.check_model_load()
        with gate.register_active_client("fixture"):
            gate.check_presend()
            client = HTTPConnection("127.0.0.1", int(sys.argv[2]), timeout=30)
            client.request("POST", "/api/chat", json.dumps({"model": model, "messages": []}))
            client.getresponse()
    except GateRefused:
        sys.exit(42)
    sys.exit(0)


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({'models': [{'name': model, 'digest': 'd8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04'}]})

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        if self.path == '/api/show':
            self.reply({'details': {'quantization_level': 'Q4_K_M'}, 'capabilities': ['thinking'], 'thinking': {'values': [True, False]}})
        elif self.path == '/api/chat':
            (root / 'request-arrived').write_text(self.path)
            time.sleep(45)

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
(root / 'fixture-port').write_text(str(server.server_port))
server.serve_forever()
