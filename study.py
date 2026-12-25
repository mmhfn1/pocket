"""When does checking a small model's steps help it learn, and when doesn't it?

Each model is trained three times from the same start, on the same puzzles, with the same limit on lessons a round:
    lean   every exact kind of step that proof.py can read is checked, and a verdict counts only if Lean's kernel confirms it
    sums   only plain sums are checked, by exact arithmetic in code
    none   only the final answer is marked
Checking is used in four places: a right answer with a false step is not praised, right answers with checked working come first,
a wrong answer is corrected at its first false step and carried on, and the false step itself is set against the corrected one.

    .venv/Scripts/python study.py                  every run still to do, in order; resumes where it stopped (STOP file or Ctrl+C)
    .venv/Scripts/python study.py --at 3           the same, starting at 3 o'clock
    .venv/Scripts/python study.py --run MODEL ARM SEED

Every version sits the same exam after every round, whatever it scores: nothing is accepted, rejected or left out. Each exam is a
line in run/study/results.jsonl, each start, stop and crash a line in run/study/ledger.jsonl, and every answer is kept.
"""
import argparse, ctypes, gzip, hashlib, json, os, random, statistics, subprocess, sys, threading, time

import link

HERE = link.HERE
MODELS = ("granite", "minicpm5-2b", "qwen3.5-2b", "qwen3.5-0.8b", "lfm3-1.7b", "gemma-4-e2b", "ministral-3-3b")  # best three first
ARMS = ("lean", "sums", "none")
SMALL = bool(os.environ.get("STUDY_SMALL"))  # a few minutes, to see that a model works from start to finish
SEEDS = (1,) if SMALL else (1, 2, 3, 4)  # seed 1 is the pilot
ROUNDS, PUZZLES, TRIES, PAIRS = (1, 30, 4, 16) if SMALL else (3, 900, 6, 512)
EXAM = (60, 16, 2, 20) if SMALL else (1500, 400, 50, 1319)  # practised kinds, kinds never practised, each of four more, GSM8K
RECIPE = {"lr": 3e-5, "tries": TRIES, "temperature": 0.8, "epochs": 1, "puzzles": PUZZLES}
STUDY = os.path.join(HERE, "run", "study-small" if SMALL else "study")


def note(name, rec):
    os.makedirs(STUDY, exist_ok=True)
    with open(os.path.join(STUDY, name), "a", encoding="utf-8") as f:
        f.write(json.dumps({**rec, "at": int(time.time())}) + "\n")


def keep(path, value):
    with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(value, f)
    os.replace(path + ".tmp", path)


def kept(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


# ---------- one run ----------

def room():
    """Gigabytes this PC can still promise to programs."""
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("ram", "ram_free", "page", "page_free", "virt", "virt_free", "ext")]
    if os.name != "nt":
        return 99
    s = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.page_free / 1e9


def wait_for_room(need):
    """Other programs come first: nothing heavy starts until there is this much to spare."""
    import mine
    while room() < need:
        mine.live(stage="waiting for other programs to free some memory", total=0, samples=[])
        time.sleep(20)


def exam_ids():
    """The same for every model, version and seed, and never trained on."""
    import mine
    path = os.path.join(STUDY, "exam.json.gz")
    if not os.path.exists(path):
        easy = dict.fromkeys(mine.PRACTICE, 0)
        keep(path, {"practised": mine.fresh(EXAM[0], 40_000_000, easy, []), "guard": mine.fresh(EXAM[1], 40_000_000, {}, [], mine.GUARD),
                    "unseen": [f"{t}:40000000:{i}" for t in mine.UNSEEN for i in range(EXAM[2])], "gsm8k": [f"gsm8k:0:{i}" for i in range(EXAM[3])]})
    return kept(path)


def dig_ids(seed, n):
    import mine
    from puzzles import puzzle
    path = os.path.join(STUDY, f"puzzles-{seed}-{n}.json.gz")
    if not os.path.exists(path):
        asked = [puzzle(p)[1]["question"] for part in exam_ids().values() for p in part]
        keep(path, mine.fresh(PUZZLES, 50_000_000 + 1_000_000 * seed + 20_000 * n, dict.fromkeys(mine.PRACTICE, 0), asked))
    return kept(path)


def sit(brain, tok, arm, seed, n, extra):
    """The exam. Every answer is kept; how sound the working is gets measured the same way for every version."""
    import mine
    from proof import claims
    from puzzles import puzzle, right
    ids = exam_ids()
    parts = ["practised", "guard", "unseen"] + ["gsm8k"] * (n in (0, ROUNDS))  # the outside test: only before and after
    pids = [p for part in parts for p in ids[part]]
    got = mine.answer(brain, tok, pids, stage="exam")
    keep(os.path.join(mine.RUN, f"exam-{n}.json.gz"), list(zip(pids, got)))
    rec, at, kinds = {}, 0, {}
    for part in parts:
        marks = []
        for p, (text, _, wrote, done) in zip(ids[part], got[at:at + len(ids[part])]):
            steps = claims(text, puzzle(p)[1]["question"])
            marks.append((bool(done and right(p, text)), wrote, bool(steps), any(not c[1] for c in steps), done))
            kinds.setdefault(p.split(":")[0], []).append(marks[-1][0])
        at += len(ids[part])
        mean = lambda k: round(statistics.mean(m[k] for m in marks), 4)
        rec[part] = {"n": len(marks), "right": mean(0), "tokens": round(mean(1), 1), "checkable": mean(2), "false_step": mean(3), "finished": mean(4)}
    note("results.jsonl", {"model": mine.NAME, "arm": arm, "seed": seed, "round": n, **rec, "kinds": {k: [sum(v), len(v)] for k, v in kinds.items()}, **extra})


def step_pairs(tries, got, false, sure, wide):
    """[(puzzle, up to and including the corrected step, the same with the false one, None)]: a lesson about that step alone."""
    from proof import mend
    out, used = [], {}
    for k in sorted(false):
        m = mend(got[k][0], wide)
        if m and (sure is None or sure.get(m[1])) and used.get(tries[k], 0) < 2:
            used[tries[k]] = used.get(tries[k], 0) + 1
            out.append((tries[k], m[0], got[k][0][:m[2]], None))
    return out


def lessons_for(arm, brain, tok, tries, got, rng):
    """(PAIRS lessons at most, what they were made of). At most half come from checked steps, unless the others run out, so that
    checking can only change which lessons are learnt and not how many."""
    import mine
    from proof import claims, prove
    from puzzles import puzzle
    if arm == "none":
        special, pool, said = [], mine.choose(tries, got), {}
    else:
        wide = arm == "lean"
        steps = [claims(g[0], puzzle(p)[1]["question"], wide) for p, g in zip(tries, got)]
        mine.live(stage="checking every step", total=0, samples=[])
        sure = prove([c for s in steps for c in s]) if wide else None
        ok = lambda c: sure is None or sure[c]
        false = {k for k, s in enumerate(steps) if any(not c[1] and ok(c) for c in s)}
        proved = {k for k, s in enumerate(steps) if s and all(c[1] and ok(c) for c in s)}
        fixed, single = mine.lessons(brain, tok, tries, got, false, wide), step_pairs(tries, got, false, sure, wide)
        special, pool = fixed + single, mine.choose(tries, got, false, proved)
        said = {"steps_checked": sum(map(len, steps)), "answers_checked": sum(map(bool, steps)), "answers_false": len(false),
                "unconfirmed": sum(not v for v in sure.values()) if sure is not None else 0, "corrected_found": len(fixed), "steps_found": len(single)}
    rng.shuffle(special)
    rng.shuffle(pool)
    some = special[:max(PAIRS // 2, PAIRS - len(pool))]
    pairs = some + pool[:PAIRS - len(some)]
    rng.shuffle(pairs)
    return pairs, {**said, "pairs": len(pairs), "pairs_found": len(pool), "from_correction": sum(p[3] is not None for p in some), "from_steps": sum(p[3] is None for p in some)}


def start(gguf):
    import mine
    wait_for_room(6 + os.path.getsize(gguf) / 1e9)
    return mine.Brain(gguf)


def run(arm, seed):
    """Everything is saved as it goes, so a run that was stopped carries on from its last finished part."""
    import mine
    from puzzles import right
    tok, base = mine.tokenizer(), os.path.join(STUDY, mine.NAME, "base")
    path = lambda name: os.path.join(mine.RUN, name)
    os.makedirs(mine.RUN, exist_ok=True)
    os.makedirs(base, exist_ok=True)
    show = lambda n, **k: mine.live(round=n, of=ROUNDS, base=mine.NAME, arm=arm, seed=seed, recipe=RECIPE, round_started=time.time(), pairs=[], trained=0, **k)
    gguf = os.path.join(base, "base.gguf")
    if not os.path.exists(gguf):
        show(0, stage="building the compressed file")
        mine.small_file(mine.BASE, gguf + ".part")
        os.replace(gguf + ".part", gguf)
    if arm == "base":
        show(0)
        brain = start(gguf)
        try:
            return sit(brain, tok, "base", 0, 0, {})
        finally:
            brain.close()
    for n in range(1, ROUNDS + 1):
        if os.path.exists(path(f"done-{n}")):
            continue
        t0, mine.Rest.paused = time.time(), 0
        mine.USED.update(read=0, wrote=0)
        show(n)
        was, new = path(f"round-{n - 1}"), path(f"round-{n}")
        if not os.path.exists(new + ".gguf") or not os.path.exists(path(f"learnt-{n}.json")):
            brain = start(gguf if n == 1 else was + ".gguf")
            try:
                tries = [p for p in dig_ids(seed, n) for _ in range(TRIES)]
                file = os.path.join(base, f"dig-{seed}.json.gz") if n == 1 else path(f"dig-{n}.json.gz")  # round 1 starts from the same answers
                if not os.path.exists(file):
                    keep(file, mine.answer(brain, tok, tries, RECIPE["temperature"], seed=100 * seed + n, stage="practising"))
                got = [tuple(g) for g in kept(file)]
                pairs, said = lessons_for(arm, brain, tok, tries, got, random.Random(100 * seed + n))
            finally:
                brain.close()
            keep(path(f"pairs-{n}.json.gz"), pairs)
            wait_for_room(24 * mine.VRAM + 2)  # Windows counts the card's share too
            loss, trained = mine.learn(pairs, RECIPE, 100 * seed + n, was if n > 1 else path("none"), new)
            mine.save(f"learnt-{n}.json", {**said, "loss": round(loss, 4), "trained": trained,
                                           "practice_right": round(statistics.mean(bool(g[3] and right(p, g[0])) for p, g in zip(tries, got)), 4)})
        with open(path(f"learnt-{n}.json"), encoding="utf-8") as f:
            said = json.load(f)
        brain = start(new + ".gguf")
        try:
            sit(brain, tok, arm, seed, n, {**said, "minutes": round((time.time() - t0) / 60, 1), "paused_min": round(mine.Rest.paused / 60, 1)})
        finally:
            brain.close()
        open(path(f"done-{n}"), "w").close()
        for old in [was] * (n > 1) + [new] * (n == ROUNDS):
            os.remove(old + ".gguf")  # can be rebuilt from the add-on, which is kept; all 84 last ones would fill the disk


# ---------- all of them ----------

def folder(model, arm, seed):
    return os.path.join(STUDY, model, "base" if arm == "base" else f"{arm}-{seed}")


def finished(model, arm, seed, results):
    return any((r["model"], r["arm"], r["seed"], r["round"]) == (model, arm, seed, 0 if arm == "base" else ROUNDS) for r in results)


def jobs():
    """Best three first, then the rest, then everything again with new puzzles. The order of the three versions is shuffled, so
    that none always runs when the PC is warm or busy."""
    ready = [m for m in MODELS if os.path.exists(os.path.join(HERE, "models", m, "READY"))]
    for seed in SEEDS:
        for m in ready:
            if seed == 1:
                yield m, "base", 0
            for arm in random.Random(f"{m}{seed}").sample(ARMS, 3):
                yield m, arm, seed


def summary():
    keys = ("model", "arm", "seed", "round", "practised", "guard", "unseen", "gsm8k", "minutes", "from_correction", "from_steps", "pairs", "at")
    results = link.rows(os.path.join(STUDY, "results.jsonl"))
    todo = [j for j in jobs() if not finished(*j, results)]
    from findings import GROUPS
    part = lambda r, g: [sum(r["kinds"][k][i] for k in GROUPS[g] if k in r["kinds"]) for i in (0, 1)]
    return {"study": {"results": [{**{k: r[k] for k in keys if k in r}, "groups": {g: part(r, g) for g in ("lean only", "both", "neither")}} for r in results], "rounds": ROUNDS, "left": len(todo), "next": todo[:4], "arms": ARMS}, "own": False}


def main(at):
    said = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    code = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("study.py", "mine.py", "proof.py", "puzzles.py")}
    if at is not None:
        t = time.localtime()
        time.sleep(((at - t.tm_hour) * 3600 - t.tm_min * 60 - t.tm_sec) % 86400)
    if os.name == "nt":  # no idle sleep while this runs; nothing changes in Settings
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    link.more = summary
    host, stop = link.mini(), os.path.join(HERE, "STOP")
    if host and not SMALL:
        threading.Thread(target=link.feed, args=(host,), daemon=True).start()
    failed = {}
    while not os.path.exists(stop):
        results = link.rows(os.path.join(STUDY, "results.jsonl"))
        job = next((j for j in jobs() if not finished(*j, results) and failed.get(j, 0) < 2), None)
        if not job:
            break
        model, arm, seed = job
        link.RUN = folder(*job)
        note("ledger.jsonl", {"what": "start", "model": model, "arm": arm, "seed": seed, "commit": said, "code": code})
        done = subprocess.run([sys.executable, "-W", "ignore", "-u", os.path.abspath(__file__), "--run", model, arm, str(seed)], stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "BASE_MODEL": model, "RUN_NAME": os.path.relpath(folder(*job), os.path.join(HERE, "run"))})
        note("ledger.jsonl", {"what": "finished" if not done.returncode else "crashed", "model": model, "arm": arm, "seed": seed, "error": done.stderr[-5000:] if done.returncode else ""})
        if done.returncode:
            failed[job] = failed.get(job, 0) + 1
            print(job, "crashed:", done.stderr[-600:], flush=True)
            time.sleep(60)
    print("study stopped" if os.path.exists(stop) else "study finished", failed or "", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--at", type=int)
    ap.add_argument("--run", nargs=3)
    a = ap.parse_args()
    if a.run:
        run(a.run[1], int(a.run[2]))
    else:
        main(a.at)
