"""End-to-end check with a fake model server. Run: python test_bench.py"""
import json, os, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

class H(BaseHTTPRequestHandler):
    def reply(self, o):
        b = json.dumps(o).encode()
        self.send_response(200), self.send_header("Content-Length", str(len(b))), self.end_headers(), self.wfile.write(b)

    def do_GET(self):
        self.reply([{"is_processing": False, "id_task": 1}])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            return self.reply({"prompt": "Q:"})
        if self.path == "/tokenize":
            return self.reply({"tokens": body["content"].split()})
        if self.path == "/completion":  # carries on well, but only from the corrected step
            good = body["prompt"] == "Q:7 * 8 = 56\n" and body["n_predict"] == 395
            return self.reply({"content": "Answer: 56" if good else "Answer: lost", "stop_type": "eos", "tokens_predicted": 4})
        self.reply({"choices": [{"message": {"content": "!!!!!!!!" if "garbage" in " ".join(sys.argv) else "Answer: 2"}}],
                    "timings": dict(prompt_n=100, prompt_ms=1000, predicted_n=50, predicted_ms=5000)})

    def log_message(self, *a):
        pass


if "--port" in sys.argv:  # acting as llama-server
    if "broken" in sys.argv[sys.argv.index("-m") + 1]:
        sys.exit(1)
    HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()

import bench

with tempfile.TemporaryDirectory() as d:  # the race with false steps corrected
    keep, bench.THINK, bench.OUT = (bench.THINK, bench.OUT), os.path.join(d, "think.jsonl"), os.path.join(d, "out.jsonl")
    os.environ["LLAMA_SERVER"] = f'"{sys.executable.replace(os.sep, "/")}" "{os.path.abspath(__file__).replace(os.sep, "/")}"'
    idle = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=idle.serve_forever, daemon=True).start()
    bench.NEIGHBOUR = f"http://127.0.0.1:{idle.server_port}"
    was = dict(model="m.gguf", mode="think", cut=False, ms=2000, gen_n=20, err=None, shared=False, mem_mb=1)
    with open(bench.THINK, "w") as f:
        for i, text in (("a", "7 * 8 = 54\nAnswer: 54"), ("b", "7 * 8 = 56\nAnswer: 56")):
            f.write(json.dumps({**was, "id": i, "text": text}) + "\n")
    for _ in range(2):  # the second time there is nothing left to do
        bench.lean([os.path.join(d, "m.gguf")], [{"id": "a", "question": "7*8?"}, {"id": "b", "question": "7*8?"}])
    b, a = [r for r in bench.results(bench.THINK) if r["mode"] == "lean"]
    assert a["text"] == "7 * 8 = 56\nAnswer: 56" and len(a["fixes"]) == 1 and a["gen_n"] == 24 and 2000 <= a["ms"] < 9000, a
    assert b["text"] == "7 * 8 = 56\nAnswer: 56" and b["fixes"] == [] and b["ms"] < 2100, b
    bench.THINK, bench.OUT = keep

with tempfile.TemporaryDirectory() as d:
    models = [os.path.join(d, n) for n in ("good.gguf", "broken.gguf", "garbage.gguf")]
    for m in models:
        open(m, "w").close()
    bench.THINK, bench.OUT = os.path.join(d, "think.jsonl"), os.path.join(d, "out.jsonl")
    for _ in range(2):  # the second run finds everything done
        bench.think(models, [{"id": "a", "question": "Q?"}])
    rows = bench.results(bench.THINK)
    assert [(r["model"], r["mode"]) for r in rows] == [("good.gguf", "direct"), ("good.gguf", "think")], rows  # one that can't start, or writes garbage, is skipped
    assert rows[0]["ms"] == 6000 and not rows[0]["shared"], rows
print("ok")
