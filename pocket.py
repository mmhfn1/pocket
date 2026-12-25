"""Test your own models on your own machine, and watch it live.

    python pocket.py test my-model.gguf other.gguf     60 reasoning puzzles for each, then the league table; resumes if stopped
    python pocket.py test my-model.gguf --puzzles 200 --correct     more puzzles, then again with false steps corrected
    python pocket.py dashboard                         the live page, at http://localhost:8097, for you only
    python pocket.py scores                            the table again

Needs llama.cpp's llama-server, on your PATH or named in LLAMA_SERVER. Any model it can run will do. Nothing leaves your machine.
"""
import argparse, json, os, shlex, shutil, signal, sys, threading, webbrowser

import bench
from puzzles import TASKS, make, table

HERE = os.path.dirname(os.path.abspath(__file__))
PUZZLES = os.path.join(HERE, "problems.json")


def scores():
    rows = table(bench.results(bench.THINK))
    if not rows:
        return print("No results yet. Start with: python pocket.py test <model.gguf>")
    rows = [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
    wide = {k: max(len(k), *(len(r[k]) for r in rows)) for k in rows[0]}
    for r in ({k: k for k in wide}, *rows):
        print("  ".join(r[k].ljust(n) for k, n in wide.items()).rstrip())


def test(models, n, correct):
    models = [os.path.abspath(os.path.expanduser(m)) for m in models]
    missing = [m for m in models if not os.path.isfile(m)]
    if missing:
        sys.exit(f"No such file: {', '.join(missing)}")
    server = shlex.split(os.environ.get("LLAMA_SERVER", "llama-server"))[0]
    if not shutil.which(server):
        sys.exit("llama-server was not found. Install llama.cpp (https://github.com/ggml-org/llama.cpp), or set LLAMA_SERVER to where it is.")
    problems = make(-(-n // len(TASKS)), 1)[:n]  # the same puzzles every time, so that models tested months apart still compare
    had = json.load(open(PUZZLES, encoding="utf-8")) if os.path.exists(PUZZLES) else []
    if len(problems) > len(had):
        with open(PUZZLES, "w", encoding="utf-8") as f:
            json.dump(problems, f)
    bench.think(models, problems, ("think",))
    if correct:
        bench.lean(models, problems)
    scores()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    do = ap.add_subparsers(dest="do", required=True)
    t = do.add_parser("test")
    t.add_argument("models", nargs="+")
    t.add_argument("--puzzles", type=int, default=60)
    t.add_argument("--correct", action="store_true", help="also with false steps corrected")
    d = do.add_parser("dashboard")
    d.add_argument("--port", type=int, default=8097)
    d.add_argument("--no-browser", action="store_true")
    do.add_parser("scores")
    a = ap.parse_args()
    if a.do == "test":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that a stopped test also stops its model server
        test(a.models, a.puzzles, a.correct)
    elif a.do == "scores":
        scores()
    else:
        import monitor
        print(f"Dashboard at http://localhost:{a.port} (Ctrl+C stops it)", flush=True)
        if not a.no_browser:
            threading.Timer(1, webbrowser.open, (f"http://localhost:{a.port}",)).start()
        monitor.serve(a.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Run the same command again to carry on.")
