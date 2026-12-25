"""The study's choices and its analysis, without a model. Run: .venv/Scripts/python test_study.py"""
import random
import findings, mine, study
from proof import mend

ids = lambda k: [f"{k}:1:{i}" for i in range(50)]
kinds = findings.GROUPS["practised"] + findings.GROUPS["never practised"] + ("gsm8k",)
assert sorted(findings.GROUPS["practised"]) == sorted(mine.PRACTICE) and sorted(findings.GROUPS["never practised"]) == sorted(mine.GUARD + mine.UNSEEN)
rng = random.Random(0)


def world(lift):
    """Three models by three seeds of made-up marks: 40% right, plus lift(version, kind)."""
    luck = {p: rng.random() for k in kinds for p in ids(k)}
    return {(m, s): {a: {p: luck[p] * .5 + rng.random() * .5 < .4 + lift(a, p.split(":")[0]) for p in luck} for a in study.ARMS} for m in "abc" for s in (2, 3, 4)}


run = lambda lift, which: findings.test(world(lift), *findings.PRIMARY[which][1:], reps=200)
x, lo, hi, p = run(lambda a, k: .15 * (a == "lean" and k in findings.GROUPS["checkable"]), 0)
assert lo > 0 and p < .025, (x, lo, hi, p)                                    # a real effect where steps can be checked is found
x, lo, hi, p = run(lambda a, k: .15 * (a == "lean"), 0)
assert lo < 0 < hi, (x, lo, hi, p)                                            # the same gain everywhere is not mistaken for it
x, lo, hi, p = run(lambda a, k: 0, 1)
assert lo < 0 < hi and p > .025, (x, lo, hi, p)                               # nothing there: nothing found

p, text = "simple_equations:1:0", "56 + 1218 = 1275\nAnswer: 12"
got = [(text, 9, 9, True)] * 3
(one, two) = study.step_pairs([p] * 3, got, {0, 1, 2}, None, True)            # two a puzzle at most, each just the step
assert one == two == (p, "56 + 1218 = 1274\n", "56 + 1218 = 1275\n", None), one
assert study.step_pairs([p], got[:1], {0}, {}, True) == []                    # Lean did not confirm it: no lesson


class Brain:
    def ask(self, ids, temperature, seed, room):
        return "Answer: 13", 9, 4, True


mine.live = lambda **k: None
tok, study.PAIRS = mine.tokenizer(), 8
good, bad = ("so " * 9 + "\nAnswer: 13", 9, 9, True), ("so " * 8 + "\nAnswer: 12", 9, 8, True)
more = [f"simple_equations:1:{i}" for i in range(1, 9)]
from puzzles import puzzle
tries = [p] * 3 + [q for q in more for _ in (0, 1)]
all_ = got[:2] + [good] + [g for q in more for g in ((f"so so\nAnswer: {puzzle(q)[1]['answer']}", 9, 9, True), bad)]
made = {a: study.lessons_for(a, Brain(), tok, tries, all_, random.Random(1)) for a in study.ARMS}
assert {len(m[0]) for m in made.values()} == {8}, {a: m[1] for a, m in made.items()}   # the same number of lessons for every version
assert not made["none"][1]["from_steps"] and 0 < made["lean"][1]["from_steps"] + made["lean"][1]["from_correction"] <= 4
assert mine.closing(tok) == tok.eos_token_id
print("ok")
