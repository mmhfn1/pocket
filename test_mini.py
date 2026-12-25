"""Rounds on the mini PC and the handover, with a pretend model and pretend learning. Run: .venv/Scripts/python test_mini.py"""
import contextlib, json, os, tempfile, time, zlib

import bench, edge, link, mine, mini
from puzzles import puzzle

good, bad = (True, 2.0, 50), (False, 2.0, 50)
assert mini.verdict(True, 0.01, [good], [good]) == "accepted"
assert mini.verdict(False, 0.4, [good] * 10, [good] * 10) == "keeps learning"          # too close to call
assert mini.verdict(False, 0.9, [good] * 10, [good] * 10) == "dropped"                 # looks worse
assert mini.verdict(False, 0.1, [good] * 10, [good] * 9 + [bad]) == "dropped"          # better at practice, forgetting the rest

assert link.newer({"round": 5}, {"round": 4}) and not link.newer({"round": 4}, {"round": 4}) and not link.newer({}, {})

with tempfile.TemporaryDirectory() as d:
    mine.RUN, mine.BASE, link.FEED = d, d, os.path.join(d, "pc.json")
    with open(os.path.join(d, "config.json"), "w") as f:
        f.write('{"eos_token_id": 0}')
    mini.EXAM, mini.HOLD, mini.PAIRS = 60, 16, 8
    mini.RECIPE.update(tries=2, puzzles=30)
    state = {"round": 20, "champion": "round-20", "wins": 5, "misses": 0, "recipe": mine.START, "by": "x", "levels": {"countdown": 0}, "trained": []}
    put = lambda s: mine.save("state.json", s)
    put(state)
    os.mkdir(os.path.join(d, "round-20"))
    for f in ("round-20.gguf", "round-3.gguf"):
        open(os.path.join(d, f), "w").close()

    # the PC's live numbers say whose turn it is, and only for as long as they keep coming
    assert not link.pc_training()
    with open(link.FEED, "w") as f:
        f.write('{"live": {"stage": "learning"}}')
    assert link.pc_training() and link.fed()["live"]["stage"] == "learning"
    os.utime(link.FEED, (time.time() - 60,) * 2)
    assert not link.pc_training()

    skill, now, asked = {"round-20": 0.4, "round-21": 0.4, "round-22": 0.95}, [None], [0]

    @contextlib.contextmanager
    def serve(path):
        now[0] = os.path.basename(path)[:-5]
        assert os.path.exists(path), path
        yield 1

    everything = {}

    def post(path, body):
        if path == "/apply-template":
            return {"prompt": body["messages"][0]["content"]}
        if path == "/tokenize":
            return {"tokens": list(range(len(body["content"].split())))}
        asked[0] += 1
        q = body["prompt"].split("\n\n" + mine.RULE)[0]
        ok = (zlib.crc32(f"{q}{body['seed'] if body['temperature'] else 0}".encode()) % 1000) / 1000 < skill[now[0]]
        return {"content": f"so\nAnswer: {everything[q] if ok else 'none'}", "tokens_evaluated": 50, "tokens_predicted": 20, "stop_type": "eos"}

    fresh = mine.fresh

    def noted(*a, **k):
        out = fresh(*a, **k)
        everything.update({puzzle(p)[1]["question"]: puzzle(p)[1]["answer"] for p in out})
        return out
    mine.fresh, bench.serve, bench.post, bench.wait_quiet = noted, serve, post, lambda *a: True

    def learn(base, addon, out, rows, loss_of, lr, seed, turn):
        assert 0 < len(rows) <= 8 and all(r[0] and r[1] for r in rows)
        turn(stage="learning", done=1, total=2, started=time.time())
        turn(step={"round": seed, "step": 1})
        os.mkdir(out)
        return 0.5, 100, []
    edge.learn, edge.refile = learn, lambda base, addon, old, new: open(new, "w").close()

    class Again(Exception):
        pass

    def execv(*a):
        raise Again
    os.execv = execv

    def go():
        while True:  # after learning it starts itself again, and must carry on without asking anything twice
            s = mini.load()
            mini.tidy(s)
            try:
                return mini.one_round(s)
            except Again:
                pass
    go()
    first = asked[0]
    assert first == 30 * 2 + 2 * (60 + 16), first
    s = mini.load()
    assert not os.path.exists(os.path.join(d, "round-3.gguf")) and s["round"] == 21, s
    # a dead heat: the next round builds on it, still judged against the champion
    assert s["champion"] == "round-20" and s["learner"] == "round-21"
    go()
    s, log = mini.load(), link.rows(os.path.join(d, "log.jsonl"))
    assert s["champion"] == "round-22" and log[-1]["won"] and s["check"] == 22 and not s.get("learner"), log[-1]
    mini.tidy(s)
    assert sorted(f for f in os.listdir(d) if f.startswith("round-2")) == ["round-20", "round-22", "round-22.gguf"], os.listdir(d)

    # nothing solved, so nothing to learn from: on to new puzzles, not round and round
    skill["round-22"], count = 0, len(log)
    go()
    s = mini.load()
    assert s["round"] == 23 and s["champion"] == "round-22" and len(link.rows(os.path.join(d, "log.jsonl"))) == count

    # the PC took a turn in the middle of a round: what it left counts, not what was under way
    with open(link.FEED, "w") as f:
        f.write('{"live": {}}')
    naps = []

    def sleep(n):
        naps.append(n)
        put({**s, "round": 24})
        os.utime(link.FEED, (0, 0))
    mini.time.sleep, real = sleep, time.sleep
    try:
        mini.turn(s)
        raise AssertionError("should have started again from the PC's version")
    except mini.Moved:
        assert naps
    mini.time.sleep = real
print("ok")
