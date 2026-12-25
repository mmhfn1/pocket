"""The trainer for the mini PC: the same idea as mine.py, cut to fit a small machine that is always on.

    .venv/bin/python mini.py                run until stopped

It works while the PC is off, and carries on from whatever version the PC left; while the PC trains, it waits (see link.py).
Each round: practise with the learner, learn from right against wrong and from corrected steps, then both the champion and the
learner sit a fresh exam. A small round moves the model little, so there are three verdicts, not two: surely better replaces the
champion, looking worse is dropped, and anything between keeps learning from where it is.

Every answer is saved as it is written, so a restart loses at most the one being written, or the learning under way.
"""
import json, os, random, shutil, signal, statistics, sys, time

import torch

import bench, edge, link, mine
from proof import claims, mend
from puzzles import make, puzzle, right

os.nice(15) if hasattr(os, "nice") else None  # everything else on this machine goes first
RECIPE = {"lr": 1e-4, "tries": 4, "temperature": 0.8, "epochs": 1, "puzzles": 90}  # few steps a round, so each is larger than on the PC
EXAM, HOLD, PAIRS, LEAST = 150, 64, 64, 8
path = lambda name: os.path.join(mine.RUN, name)


class Moved(Exception):
    """The PC took over and left another version: start again from that."""


def load():
    with open(path("state.json"), encoding="utf-8") as f:
        state = json.load(f)
    state["levels"] = {**dict.fromkeys(mine.PRACTICE, 0), **state["levels"]}  # kinds added since it was saved
    return state


def turn(state, cool=45):
    """Called before every small piece of work: waits for the PC, for the other model here, and for the chip to cool."""
    if link.pc_training():
        mine.live(stage="waiting: the PC is training", total=0, samples=[])
        while link.pc_training():
            time.sleep(20)
        now = load()
        if (now["round"], now["champion"]) != (state["round"], state["champion"]):
            raise Moved
    while not bench.wait_quiet(bench.NEIGHBOUR, cool):
        pass


def answers(state, model, part, pids, temperature=0.0, stage="exam"):
    """[(text, tokens read, tokens written, finished)] in the order given. Those already in this round's work file are kept."""
    n, note = state["round"] + 1, path("work.jsonl")
    have = {w["k"]: w["got"] for w in link.rows(note) if (w["round"], w["part"]) == (n, part)}
    todo, t0 = [k for k in range(len(pids)) if k not in have], time.time()
    mine.live(stage=stage, done=len(have), total=len(pids), started=t0, stage_read=0, stage_wrote=0, samples=[])
    if todo:
        with bench.serve(path(model + ".gguf")) as pid:
            if not pid:
                raise OSError("the model server did not start, see results.jsonl.server.log")
            for k in todo:
                turn(state)
                q = f"{puzzle(pids[k])[1]['question']}\n\n{mine.RULE}"
                prompt = bench.post("/apply-template", {"messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
                out = bench.post("/completion", {"prompt": prompt, "n_predict": mine.LIMIT, "temperature": temperature, "seed": n * 100_003 + k,
                                                 "samplers": ["top_k", "top_p", "temperature"], "top_k": 64 if temperature else 1, "top_p": 0.95, "cache_prompt": False})
                have[k] = (out["content"], out["tokens_evaluated"], out["tokens_predicted"], out["stop_type"] == "eos")
                mine.append("work.jsonl", {"round": n, "part": part, "k": k, "got": have[k]})
                mine.USED["read"] += have[k][1]
                mine.USED["wrote"] += have[k][2]
                mine.live(done=len(have), stage_read=mine.LIVE["stage_read"] + have[k][1], stage_wrote=mine.LIVE["stage_wrote"] + have[k][2],
                          used=mine.USED, started=t0, fresh=len(have) - (len(pids) - len(todo)), samples=[mine.sample(pids[k], have[k][0], have[k][2], have[k][3])])
    return [tuple(have[k]) for k in range(len(pids))]


def lessons(state, model, tries, got, false):
    """[(puzzle, corrected answer, the model's own wrong one, whether that finished)], as mine.lessons, one at a time."""
    picked, note, n = {}, path("work.jsonl"), state["round"] + 1
    for k in sorted(false):
        if tries[k] not in picked and not (got[k][3] and right(tries[k], got[k][0])) and mend(got[k][0]):
            picked[tries[k]] = k
    have = {w["k"]: w["got"] for w in link.rows(note) if (w["round"], w["part"]) == (n, "lesson")}
    if set(picked.values()) - set(have):
        with bench.serve(path(model + ".gguf")) as pid:
            if not pid:
                raise OSError("the model server did not start, see results.jsonl.server.log")
            for i, (p, k) in enumerate(picked.items()):
                if k not in have:
                    turn(state)
                    mine.live(stage="correcting false steps", done=i, total=len(picked), started=time.time(), samples=[])
                    out = bench.corrected(puzzle(p)[1]["question"], {"text": got[k][0], "gen_n": 0, "ms": 0, "cut": False}, most=4)
                    have[k] = out["text"] if not out["cut"] and not mend(out["text"]) and right(p, out["text"]) else None
                    mine.append("work.jsonl", {"round": n, "part": "lesson", "k": k, "got": have[k]})
    return [(p, have[k], got[k][0], got[k][3]) for p, k in picked.items() if have[k]]


def words(state, model, pairs):
    """The pairs as word numbers, which only the model server here can make."""
    with open(os.path.join(mine.BASE, "config.json"), encoding="utf-8") as f:
        end = json.load(f)["eos_token_id"]
    ids = lambda text, special=False: bench.post("/tokenize", {"content": text, "add_special": False, "parse_special": special})["tokens"]
    out = []
    with bench.serve(path(model + ".gguf")) as pid:
        if not pid:
            raise OSError("the model server did not start, see results.jsonl.server.log")
        for p, good, bad, done in pairs:
            q = f"{puzzle(p)[1]['question']}\n\n{mine.RULE}"
            q = ids(bench.post("/apply-template", {"messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"], True)
            out.append((q, ids(good) + [end], ids(bad) + [end] * done))
    return [r for r in out if len(r[0]) + max(len(r[1]), len(r[2])) <= 700]


def verdict(won, chance_worse, old_guard, new_guard):
    if won:
        return "accepted"
    return "dropped" if chance_worse > 0.8 or mine.share(new_guard) < mine.share(old_guard) - 0.08 else "keeps learning"


def tidy(state):
    """Keeps every champion's add-on, and full files only for the two versions in use."""
    n = state["round"] + 1
    keep = {"base", state["champion"], state.get("learner")} | {f"round-{n}" for w in link.rows(path("work.jsonl")) if (w["round"], w["part"]) == (n, "learnt")}
    for f in os.listdir(mine.RUN):
        if f.endswith(".gguf") and f[:-5] not in keep:
            os.remove(path(f))
        if f.startswith("round-") and os.path.isdir(path(f)) and f not in keep and f not in state.get("champions", ()):
            shutil.rmtree(path(f))


def one_round(state):
    n, r, t0 = state["round"] + 1, state.setdefault("mini", dict(RECIPE)), time.time()
    champion, learner = state["champion"], state.get("learner") or state["champion"]
    started = next((w["at"] for w in link.rows(path("work.jsonl")) if w["round"] == n and w["part"] == "began"), None)
    if not started:
        with open(path("work.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"round": n, "part": "began", "at": t0}) + "\n")
    mine.USED.update(read=0, wrote=0)
    mine.live(stage="making puzzles", on="mini PC", round=n, recipe=r, champion=champion, learner=learner, by="mini PC", misses=state["misses"], base=mine.NAME,
              total=0, samples=[], pairs=[], trained=0, round_started=started or t0, levels=state["levels"])
    seen = [puzzle(p["id"])[1]["question"] for p in make(50, 1)]  # the race and the locked exam are never trained on
    test = mine.fresh(EXAM, mine.seeds(n)[0], state["levels"], state["trained"] + seen)
    guard = mine.fresh(HOLD, mine.seeds(n)[0], {}, seen, mine.GUARD)
    dig = mine.fresh(r["puzzles"], mine.seeds(n)[1], state["levels"], seen + [puzzle(p)[1]["question"] for p in test])
    tries = [p for p in dig for _ in range(r["tries"])]
    got = answers(state, learner, "dig", tries, r["temperature"], "practising")
    steps = [claims(g[0], puzzle(p)[1]["question"]) for p, g in zip(tries, got)]
    # shortcut: exact arithmetic gives these verdicts, not Lean, which has no build for this machine; it agreed on all 9,346 steps tried
    false = {k for k, s in enumerate(steps) if any(not c[1] for c in s)}
    fixed = lessons(state, learner, tries, got, false)
    pairs = fixed + [b for b in mine.choose(tries, got, false) if b[0] not in {f[0] for f in fixed}]
    pairs = random.Random(n).sample(pairs, min(PAIRS, len(pairs)))
    levels = dict(state["levels"])
    for t in mine.PRACTICE:  # harder once a type is mostly solved, easier if it is hopeless
        own = [right(p, g[0]) for p, g in zip(tries, got) if p.startswith(t + ":") and p.count(":") == 3]
        s = sum(own) / len(own) if own else 0
        state["levels"][t] = min(3, max(0, state["levels"][t] + (s > 0.7) - (s < 0.05)))
    if len(pairs) < LEAST:
        print(f"round {n}: only {len(pairs)} pairs to learn from, going on to new puzzles", flush=True)
        state["round"] = n
        return mine.save("state.json", state)
    rec = {"round": n, "on": "mini PC", "recipe": r, "by": "mini PC", "levels": levels, "pairs": len(pairs), "corrected": len(fixed),
           "steps_checked": sum(map(len, steps)), "false_steps": len(false), "dug": len(dig), "from": learner}
    new = f"round-{n}"
    if not os.path.exists(path(new + ".gguf")):  # else it was learnt before a restart
        named = {"pairs": [{"puzzle": p, "question": puzzle(p)[1]["question"], "better": g, "worse": b, "finished": d} for p, g, b, d in pairs[:12]]}
        rows, looked = words(state, learner, pairs), [0.0]

        def between(step=None, **now):
            if step:
                mine.append("steps.jsonl", step)
            elif time.time() - looked[0] > 5:
                turn(state, 70)
                looked[0] = time.time()
                mine.live(samples=[], **now, **named)
        loss, trained, _ = edge.learn(mine.BASE, path(learner), path(new), rows, mine.push, r["lr"], n, turn=between)
        mine.append("work.jsonl", {"round": n, "part": "learnt", "k": 0, "got": [loss, trained]})
        mine.live(stage="building the compressed file", total=0, samples=[])
        edge.refile(mine.BASE, path(new), path(learner + ".gguf"), path(new + ".gguf"))
        os.execv(sys.executable, [sys.executable, "-W", "ignore", "-u", *sys.argv])  # starting afresh hands back all the memory; nothing is lost
    loss, trained = next(w["got"] for w in link.rows(path("work.jsonl")) if (w["round"], w["part"]) == (n, "learnt"))
    mark = lambda pids, got: [(right(p, t), a / mine.READ + b / mine.WRITE, b) for p, (t, a, b, _) in zip(pids, got)]
    old = mark(test + guard, answers(state, champion, "old", test + guard, stage="exam: current champion"))
    now = mark(test + guard, answers(state, new, "new", test + guard, stage="exam: new version"))
    old, old_guard, now, now_guard = old[:EXAM], old[EXAM:], now[:EXAM], now[EXAM:]
    won, chance_right, chance = mine.better(old, now, old_guard, now_guard)
    said = verdict(won, mine.better(now, old, now_guard, old_guard)[1], old_guard, now_guard)
    rec |= {"right": round(mine.share(old), 3), "new_right": round(mine.share(now), 3), "tokens": round(statistics.mean(m[2] for m in old)),
            "new_tokens": round(statistics.mean(m[2] for m in now)), "per_min": round(mine.per_minute(old), 2), "new_per_min": round(mine.per_minute(now), 2),
            "chance": round(chance, 3), "chance_right": round(chance_right, 3), "guard": round(mine.share(old_guard), 3), "new_guard": round(mine.share(now_guard), 3),
            "loss": round(loss, 3), "trained": trained, "won": won, "verdict": said}
    work = [w for w in link.rows(path("work.jsonl")) if w["round"] == n and w["part"] in ("dig", "old", "new")]
    rec |= {"read": sum(w["got"][1] for w in work), "wrote": sum(w["got"][2] for w in work), "minutes": round((time.time() - (started or t0)) / 60, 1), "at": int(time.time())}
    if won:
        state["champions"] = sorted({*state.get("champions", ()), new, champion} - {"base"})
        state["trained"] = (state["trained"] + [puzzle(p)[1]["question"] for p in {p for p, *_ in pairs}])[-20000:]
        state.update(champion=new, learner=None, misses=0, wins=state["wins"] + 1, check=n)
    elif said == "dropped":
        state.update(learner=None, misses=state["misses"] + 1)
        if state["misses"] % 3 == 0:
            r["lr"] = min(3e-4, max(2e-5, r["lr"] * random.choice((0.5, 2))))
    else:
        state["learner"] = new
    state["round"] = n
    mine.append("log.jsonl", rec)
    mine.save("state.json", state)
    print(json.dumps(rec), flush=True)


def main():
    torch.set_num_threads(2)  # the two fast cores
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that the model server stops too
    while True:
        try:
            state = load()
            tidy(state)
            turn(state)
            if state.get("check"):  # a new champion sits the locked exam, which decides nothing
                n = state["check"]
                mine.live(on="mini PC", round=n, champion=state["champion"], pairs=[], round_started=time.time())
                mine.record(answers(state, state["champion"], "locked", mine.LOCKED, stage="locked exam"), n)
                state["check"] = None
                mine.save("state.json", state)
            one_round(state)
        except Moved:
            print("the PC left a newer version, starting from that", flush=True)


if __name__ == "__main__":
    main()
