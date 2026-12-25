"""The live dashboard. Run it on the machine that does the work: python pocket.py dashboard, or python monitor.py [port].

Ours runs on the mini PC, so it is up whichever machine is training, and pocket.giridharkannan.com shows it.

/ is dashboard.html, which asks /data for fresh numbers every 2 seconds; /rounds is the round-by-round report. The page is public, so
those three addresses are all it serves, and it takes no input. It listens on this machine only; the tunnel passes it on.
"""
import json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import link, report
from bench import hottest

HERE, RUN = link.HERE, link.RUN
NAME = os.environ.get("MACHINE", "this machine")
RULES = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"


def standings(rows):
    """The league table, and for the entries that had false steps corrected, how that changed their answers."""
    from puzzles import right, table
    ok = {(r["model"], r["id"], r["mode"]): bool(r["text"]) and right(r["id"], r["text"]) for r in rows}
    out = table(rows) if rows else []
    for t in out:
        if t["mode"] == "lean":
            mine = [r for r in rows if r["model"] == t["model"] and r["mode"] == "lean"]
            pairs = [(ok[r["model"], r["id"], "think"], ok[r["model"], r["id"], "lean"]) for r in mine if r["fixes"]]
            t.update(corrected=len(pairs), gained=sum(b > a for a, b in pairs), lost=sum(a > b for a, b in pairs),
                     alone=round(100 * sum(ok[r["model"], r["id"], "think"] for r in mine) / len(mine)))
    return out


race, sizes, page, lock = {"rows": [], "long": [], "now": "", "at": 0, "of": 60}, {}, {"at": 0, "body": ""}, threading.Lock()


def follow_race():
    while True:
        try:
            for key, name in (("rows", "results-think.jsonl"), ("long", "long/results-think.jsonl")):
                path = os.path.join(HERE, name)
                if os.path.exists(path) and sizes.get(key) != os.path.getsize(path):  # marking takes a while, so only when there is more
                    sizes[key] = os.path.getsize(path)
                    race[key] = standings(link.rows(path))
            race["now"] = (link.read(os.path.join(HERE, "race.log")).strip().splitlines() or [""])[-1]
            race["of"] = len(json.loads(link.read(os.path.join(HERE, "problems.json")) or "[]")) or 60
            race["at"] = time.time()
        except (ValueError, KeyError, OSError) as e:
            print("race not readable:", type(e).__name__, e, flush=True)
        time.sleep(30)


def free_gb():
    m = re.search(r"MemAvailable:\s+(\d+)", link.read("/proc/meminfo"))
    return round(int(m[1]) / 1e6, 1) if m else None


def data():
    """One look every 2 seconds, however many people are watching."""
    with lock:
        if time.time() - page["at"] >= 2:
            pc = link.fed()
            own = {**link.now(card=False), "machine": {"temp": hottest(), "free": free_gb()}}
            seen = pc or own
            last = pc or link.loads(link.read(link.FEED))  # the study's results stay on the page when the PC is off
            log = lambda name: link.rows(os.path.join(RUN, name))
            page.update(at=time.time(), body=json.dumps({"now": time.time(), "where": "PC" if pc else NAME, **seen, "study": last.get("study"), "here": own["live"] if pc else None, "rounds": log("log.jsonl"),
                                                         "checks": log("checks.jsonl"), "race": race}))
        return page["body"]


class Page(BaseHTTPRequestHandler):
    timeout = 20  # a visitor who sends nothing does not hold a place

    def do_GET(self):
        if self.path == "/data":
            body, kind = data(), "application/json"
        elif self.path == "/":
            body, kind = link.read(os.path.join(HERE, "dashboard.html")), "text/html"
        elif self.path == "/rounds":
            body, kind = report.page(*(report.rows(RUN, f) for f in ("log.jsonl", "checks.jsonl", "samples.jsonl"))), "text/html"
        else:  # nothing else in the folder is reachable
            return self.send_error(404)
        body = body.encode()
        self.send_response(200)
        for k, v in (("Content-Type", kind + "; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", RULES)):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def serve(port=8097):
    threading.Thread(target=follow_race, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", port), Page).serve_forever()


if __name__ == "__main__":
    serve(*map(int, sys.argv[1:2]))
