"""Race small models on the mini PC, on reasoning puzzles.

    python bench.py think models/race/*.gguf       # puzzles from problems.json (see puzzles.py); resumes
    python bench.py lean models/race/*.gguf        # the same reasoning again, with false steps corrected (needs proof.py)

For your own models on your own machine, pocket.py does all of this in one step.
"""
import argparse, contextlib, json, os, shlex, signal, subprocess, sys, time, urllib.request

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")
THINK = os.path.join(os.path.dirname(OUT), "results-think.jsonl")
PORT = 8099
FLAGS = "-c 4096 --parallel 1 --cache-ram 0 --reasoning off --reasoning-budget 0 " + os.environ.get("LLAMA_ARGS", "")  # e.g. "-t 2" to use two cores
NEIGHBOUR = os.environ.get("NEIGHBOUR", "")  # address of a llama.cpp server on this machine whose own work goes first, if there is one


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def hottest():
    temps = []
    for i in range(100):
        try:
            with open(f"/sys/class/thermal/thermal_zone{i}/type") as t, open(f"/sys/class/thermal/thermal_zone{i}/temp") as v:
                if t.read().startswith("cpu"):
                    temps.append(int(v.read()) / 1000)
        except (OSError, ValueError):
            pass
    return max(temps, default=None)


def memory_mb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            kb = dict(l.split(":", 1) for l in f)
        return round((int(kb["VmRSS"].split()[0]) + int(kb["VmSwap"].split()[0])) / 1024)
    except (OSError, KeyError):
        return None


def neighbour(base):
    """(busy, latest task number) of the model that lives on this machine."""
    if not base:
        return False, None
    try:
        s = get(base + "/slots")[0]
        return bool(s.get("is_processing")), s.get("id_task")
    except (OSError, IndexError):
        return False, None  # that model is down, so nothing competes for the CPU


def wait_quiet(base, max_temp=45, limit=1800):
    """That model's work always goes first, and every answer starts from a cool chip."""
    end = time.time() + limit
    while time.time() < end:
        if not neighbour(base)[0] and (hottest() or 0) < max_temp:
            return True
        time.sleep(5)
    return False


def results(path=None):
    path = path or OUT
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@contextlib.contextmanager
def serve(path):
    """Runs one model beside the resident one; gives its process id, or None if this llama.cpp can't load it."""
    name = os.path.basename(path)
    with open(OUT + ".server.log", "w") as log:
        srv = subprocess.Popen(shlex.split(os.environ.get("LLAMA_SERVER", "llama-server")) + [
            "-m", path, "--host", "127.0.0.1", "--port", str(PORT), *FLAGS.split()], stdout=log, stderr=log)
        try:
            pid = None
            for _ in range(180):
                if srv.poll() is not None:
                    break
                try:
                    get(f"http://127.0.0.1:{PORT}/health")
                    pid = srv.pid
                    break
                except OSError:
                    time.sleep(1)
            if not pid:
                print(name, "did not start, skipped (see results.jsonl.server.log)")
            yield pid
        finally:
            srv.terminate()
            srv.wait(30)


MODES = {"direct": ("Reply with the final answer only, as 'Answer: ...'.", 64),
         "think": ("Think step by step, as briefly as you can. Then finish with one line: 'Answer: ...'.", 400)}


def ask(question, mode):
    rule, limit = MODES[mode]
    body = {"messages": [{"role": "user", "content": f"{question}\n\n{rule}"}], "temperature": 0, "max_tokens": limit,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}  # same footing for every model
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    out = get(req, timeout=600)
    t, ch = out["timings"], out["choices"][0]
    return {"text": ch["message"]["content"], "cut": ch.get("finish_reason") == "length",
            "ms": t["prompt_ms"] + t["predicted_ms"], "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"],
            "gen_n": t["predicted_n"], "gen_ms": t["predicted_ms"], "err": None}


def sane(name):
    """False if this llama.cpp build and graphics card write garbage together, which would look like a very bad model."""
    if "2" in (ask("What is 1 + 1?", "think")["text"] or ""):
        return True
    print(f'{name} skipped: it does not know what 1 + 1 is, so llama-server is probably writing garbage here. Try without the graphics card, by setting LLAMA_ARGS="--device none", or another llama.cpp build.', flush=True)
    return False


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return get(req, timeout=600)


def corrected(question, row, most=8):
    """The model's reasoning answer with its first false step put right, carried on from there by the model, until no step is
    false. Every extra second and token is added to what the answer had already cost. Lean confirms the claims later, on the PC."""
    from proof import mend
    rule, limit = MODES["think"]
    t0, prompt, fixes, out = time.time(), None, [], {**row}
    while len(fixes) < most and (m := mend(out["text"] or "")):
        if prompt is None:
            prompt = post("/apply-template", {"messages": [{"role": "user", "content": f"{question}\n\n{rule}"}],
                                              "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        fixes.append(m[1][0])
        room = limit - len(post("/tokenize", {"content": m[0]})["tokens"])
        if room <= 0:
            out.update(text=m[0], cut=True)
            break
        more = post("/completion", {"prompt": prompt + m[0], "n_predict": room, "temperature": 0, "top_k": 1, "cache_prompt": False})
        out.update(text=m[0] + more["content"], cut=more["stop_type"] == "limit", gen_n=out["gen_n"] + more["tokens_predicted"])
    return {**out, "ms": row["ms"] + 1000 * (time.time() - t0), "fixes": fixes}


def lean(models, problems):
    """Reuses each model's reasoning answers from the race; only those with a false step need the model again."""
    from proof import mend
    base, asked = NEIGHBOUR, {p["id"]: p["question"] for p in problems}
    for path in models:
        name = os.path.basename(path)
        rows = [r for r in results(THINK) if r["model"] == name and r["id"] in asked and not r["err"]]
        done = {r["id"] for r in rows if r["mode"] == "lean"}
        todo = [r for r in rows if r["mode"] == "think" and r["id"] not in done]
        todo.sort(key=lambda r: mend(r["text"] or "") is not None)  # those with nothing to correct cost nothing, so they go first
        if not todo:
            continue
        with serve(path) as pid:
            if not pid:
                continue
            if not sane(name):  # also loads the weights into memory
                continue
            for i, row in enumerate(todo, 1):
                again = mend(row["text"] or "") is not None
                if again and not wait_quiet(base):
                    print("the machine stayed busy or hot for 30 minutes, stopping; run again to resume")
                    return
                before = neighbour(base)
                try:
                    r = corrected(asked[row["id"]], row)
                except (OSError, ValueError, KeyError) as e:
                    print(name, row["id"], "not corrected:", type(e).__name__, flush=True)
                    continue
                r.update(mode="lean", shared=row["shared"] or again and neighbour(base) != before, temp=hottest())
                with open(THINK, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{name} {i}/{len(todo)} lean {r['ms'] / 1000:.1f}s", flush=True)


def think(models, problems, modes=tuple(MODES)):
    """Every puzzle twice per model: answered at once, and after brief thinking. Marked later on the PC."""
    base = NEIGHBOUR
    done = {(r["model"], r["id"], r["mode"]) for r in results(THINK)}
    for path in models:
        name = os.path.basename(path)
        todo = [(p, m) for p in problems for m in modes if (name, p["id"], m) not in done]
        if not todo:
            continue
        with serve(path) as pid:
            if not pid:
                continue
            if not sane(name):  # also loads the weights into memory
                continue
            for i, (p, mode) in enumerate(todo, 1):
                if not wait_quiet(base):
                    print("the machine stayed busy or hot for 30 minutes, stopping; run again to resume")
                    return
                before = neighbour(base)
                try:
                    r = ask(p["question"], mode)
                except (OSError, ValueError, KeyError) as e:
                    r = dict(text=None, cut=False, ms=None, prompt_n=None, prompt_ms=None, gen_n=None, gen_ms=None,
                             err=type(e).__name__)
                r = {"model": name, "id": p["id"], "mode": mode, **r, "mem_mb": memory_mb(pid), "temp": hottest(),
                     "shared": neighbour(base) != before}
                with open(THINK, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{name} {i}/{len(todo)} {mode} {(r['ms'] or 0) / 1000:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["think", "lean"])
    ap.add_argument("models", nargs="*")
    ap.add_argument("--only", choices=list(MODES), help="think: just this way of answering")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so a stopped run also stops its model server
    models = [os.path.expanduser(m) for m in a.models]
    with open(os.path.join(os.path.dirname(OUT), "problems.json"), encoding="utf-8") as f:
        problems = json.load(f)
    lean(models, problems) if a.what == "lean" else think(models, problems, (a.only,) if a.only else tuple(MODES))
