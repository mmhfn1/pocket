"""The trainer's decisions, without a model. Run: .venv/Scripts/python test_mine.py"""
import json, os, sys
import mine

good, bad, slow = (True, 2.0, 50), (False, 2.0, 50), (True, 8.0, 300)
ok = [good] * 100
yes = lambda old, new, a=ok, b=ok: mine.better(old, new, a, b)[0]
half, more = [good, bad] * 150, [good] * 200 + [bad] * 100
assert yes([slow, bad] * 150, [good, bad] * 148 + [good] * 4)     # a touch more right and much quicker: accepted
assert not yes(half, half)                                        # nothing changed: refused
assert not yes([slow] * 300, [good] * 297 + [bad] * 3)            # quicker but slightly less right: refused
assert yes(half, more)                                            # clearly more right: accepted
assert not yes(half, [slow] * 200 + [bad] * 100)                  # clearly more right, but far slower: refused
assert not yes(half, more, ok, [good] * 90 + [bad] * 10)          # better at what it practises, forgetting the rest: refused

assert mine.clamp({"lr": 9, "tries": "4", "temperature": float("nan"), "junk": 1}) == {
    "lr": 1e-3, "tries": 4, "temperature": 0.8, "epochs": 1, "puzzles": 1260}
os.environ["PROPOSER"] = f'"{sys.executable}" -c "print(\'Try {{\\\"tries\\\": 99}} please\')"'
r, by = mine.propose(mine.START, [])
assert r == {**mine.START, "tries": 16} and by != "random", (r, by)
os.environ["PROPOSER"] = "exit 1"
assert mine.propose(mine.START, [])[1] == "random"  # a broken proposer never stops the run

gb = lambda weights: 24 * mine.share_of_card(weights)   # what learning was measured to hold on to, by size of the weights:
assert gb(1.75) > 5 and gb(3.26) > 5 and gb(7.7) > 9.7 and gb(10.25) > 14.2  # Qwen 0.8B, Granite, Ministral, Gemma
assert gb(10.25) + 2 < 18                                   # or it would wait for ever: this PC never has more to spare

levels = dict.fromkeys(mine.PRACTICE, 1)
dig = mine.fresh(60, 11, levels, [])
asked = [mine.puzzle(p)[1]["question"] for p in dig]
test = mine.fresh(60, 12, levels, asked)
assert not {*mine.PRACTICE} & {*mine.GUARD, *mine.UNSEEN} and not {*mine.GUARD} & {*mine.UNSEEN}
assert len(set(asked)) == 60 and not set(asked) & {mine.puzzle(p)[1]["question"] for p in test}  # exam never seen in training

asks = lambda seed: {mine.puzzle(p)[1]["question"] for p in mine.fresh(420, seed, levels, []) if p.startswith(("knights", "gsm", "calendar"))}
rounds = [asks(s) for n in (1, 2) for s in mine.seeds(n)]  # each round must bring new puzzles, not the last one's again
assert all(len(a & b) < 5 for i, a in enumerate(rounds) for b in rounds[:i]), [len(a & b) for i, a in enumerate(rounds) for b in rounds[:i]]

p = "simple_equations:1:0"  # the answer is 13
say = lambda n, x=13, done=True: ("so " * n + f"\nAnswer: {x}", 9, n, done)
pick = lambda *a: [(g.count("so"), b.count("so"), d) for _, g, b, d in mine.choose([p] * len(a), a, mine.flawed([p] * len(a), a)[0])]
assert pick(say(9), say(3), say(5), say(1, 7)) == [(5, 1, True)]                        # a middling right answer beats a wrong one
assert pick(say(5), say(1, 7), say(4, 7), say(6, 7), say(20, 7)) == [(5, 4, True), (5, 6, True)]  # the wrong ones nearest in length
assert pick(say(3), say(4), say(9)) == [(4, 9, True)] and pick(say(3), say(3)) == []    # all right: middling beats rambling, else nothing
assert pick(say(3), say(8, done=False)) == [(3, 8, False)] and pick(say(1, 7)) == []    # cut off counts as wrong; never solved is skipped
luck = ("5 + 5 = 11" + " so" * 5 + "\nAnswer: 13", 9, 5, True)
assert pick(luck, say(9), say(1, 7)) == [(9, 1, True)] and pick(luck, say(1, 7)) == []  # right by luck: neither praised nor blamed




class Fake:  # an engine that answers every simple equation with 13
    def ask(self, ids, temperature, seed):
        return "Answer: 13", 9, 4, True


class Hand:  # carries on correctly from wherever it is
    def ask(self, ids, temperature, seed, room):
        assert 0 < room < mine.LIMIT
        return " so\nAnswer: 13", 9, 4, True


tok = mine.tokenizer()
mine.live = lambda **k: None
slip, fine = ("56 + 1218 = 1275\nAnswer: 12", 9, 9, True), ("56 + 1218 = 1274\nAnswer: 12", 9, 9, True)
false = mine.flawed([p, p, "simple_equations:1:1"], [slip, slip, fine])
assert false == ({0, 1}, 3)
(got,) = mine.lessons(Hand(), tok, [p, p], [slip, slip], false[0])  # one lesson a puzzle: same up to the false step, then right
assert got == (p, "56 + 1218 = 1274\n so\nAnswer: 13", slip[0], True), got

import importlib
mine = importlib.reload(mine)
shown = []
mine.save = lambda name, value: shown.append(json.loads(json.dumps(value)))
assert len(mine.answer(Fake(), mine.tokenizer(), [p] * 5, stage="x")) == 5
assert (shown[-1]["done"], shown[-1]["total"], shown[-1]["stage_wrote"], shown[-1]["used"]) == (5, 5, 20, {"read": 45, "wrote": 20})
assert shown[-1]["samples"][0]["right"] and shown[-1]["samples"][0]["wanted"] == "13"


def locked(*a):
    raise PermissionError


mine.save = locked
mine.live(stage="y")  # the page reading the file must not stop the trainer

naps, clock = [], [1000.0]
mine.time.time = lambda: clock[0]
mine.time.sleep = lambda s: naps.append(s) or clock.__setitem__(0, clock[0] + s)
mine.fullscreen = lambda: False


def work(temp, steps):
    mine.gpu_temp = lambda: temp
    for _ in range(steps):
        clock[0] += 0.5  # half a second of work between calls
        mine.rest()
    return naps[-1]


assert work(60, 20) == 0                                   # cool: no napping
assert 0 < work(74, 20) < work(78, 20) < work(84, 20)      # warmer: longer naps, much longer past 80
assert work(60, 20) == 0                                   # cool again: full speed at once

import io, types, urllib.error  # one hiccup in Windows' sockets must not throw a whole exam away, and a dead engine must still stop it
brain, asked = mine.Brain.__new__(mine.Brain), []
mine.gate = mine.time.sleep = lambda *a: None
def flaky(req, timeout, fails=2):
    asked.append(req.data)
    if len(asked) <= fails:
        raise urllib.error.URLError(OSError(10055, "no buffer space"))
    return io.BytesIO(json.dumps({"content": "Answer: 13", "tokens_predicted": 4, "stop_type": "eos"}).encode())
mine.urllib.request.urlopen, brain.url, brain.proc = flaky, "http://x", types.SimpleNamespace(poll=lambda: None)
assert brain.ask([1, 2], 0, 7) == ("Answer: 13", 2, 4, True) and len(asked) == 3 and len(set(asked)) == 1
brain.proc.poll, asked[:] = lambda: 1, []
try:
    brain.ask([1, 2], 0, 7)
    assert False, "a dead engine went unnoticed"
except OSError:
    assert len(asked) == 1
print("ok")
