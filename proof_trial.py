"""What the Lean step checker is worth, on the 14,400 answers dug for compare2.py. No graphics card needed.
1. Do wrong steps go with wrong answers?  2. Can it pick a better answer from several tries than a plain vote can?"""
import collections, json, os, random, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor
from proof import claims, prove
from puzzles import final_answer, plain, puzzle, slips

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "run", "granite", "answers-14400.json")


def read(r):
    return claims(r["text"], puzzle(r["id"])[1]["question"]), slips(r["text"]), plain(final_answer(r["text"]))


def points(gain, reps=2000):
    rng = random.Random(0)
    m = sorted(statistics.mean(rng.choices(gain, k=len(gain))) for _ in range(reps))
    return "%+.1f (%+.1f to %+.1f)" % tuple(100 * x for x in (statistics.mean(gain), m[50], m[-51]))


if __name__ == "__main__":
    with open(FILE) as f:
        rows = json.load(f)
    t = time.time()
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(read, rows, chunksize=300))
    every = [c for g in got for c in g[0]]
    print(f"read {len(every)} steps, {len(set(every))} different, in {time.time() - t:.0f}s")
    t = time.time()
    sure = prove(every)
    print(f"Lean settled {sum(sure.values())} of {len(sure)} in {time.time() - t:.0f}s")
    print("not settled:", [c for c, ok in sure.items() if not ok][:5])
    for r, (cs, sl, said) in zip(rows, got):
        r["steps"], r["bad"] = len(cs), sum(sure[c] and not c[1] for c in cs)
        r["last"], r["oldbad"], r["said"] = next((k for k, c in enumerate(cs) if sure[c] and not c[1]), None), sl[1], " ".join(said)
    for name, use in (("Lean steps", "bad"), ("old sum check", "oldbad")):
        for ok in (True, False):
            g = [r for r in rows if r["right"] is ok]
            print(f"{name}: {'right' if ok else 'wrong'} answers with a false step {sum(r[use] > 0 for r in g)} of {len(g)}")
    g = [r for r in rows if r["steps"]]
    print("answers with any checkable step:", len(g), "| right if all steps hold", round(statistics.mean(r["right"] for r in g if not r["bad"]), 3),
          "| right if one is false", round(statistics.mean(r["right"] for r in g if r["bad"]), 3))

    groups = [rows[i:i + 8] for i in range(0, len(rows), 8)]
    assert all(len({r["id"] for r in g}) == 1 for g in groups)

    def vote(g, weigh):
        score = collections.Counter()
        for r in g:
            if r["done"] and r["said"]:
                score[r["said"]] += weigh(r)
        return next((r["right"] for r in g if score and r["said"] == score.most_common(1)[0][0] and r["done"]), False)
    ways = {"one try": lambda g, n: g[0]["right"],
            "vote": lambda g, n: vote(g[:n], lambda r: 1),
            "vote, false steps count a tenth": lambda g, n: vote(g[:n], lambda r: 0.1 if r["bad"] else 1),
            "vote, proved steps count more": lambda g, n: vote(g[:n], lambda r: 0.1 if r["bad"] else 1 + min(r["steps"], 4) / 4),
            "first with no false step": lambda g, n: next((r for r in g[:n] if r["done"] and not r["bad"]), g[0])["right"],
            "any right (ceiling)": lambda g, n: any(r["right"] for r in g[:n])}
    for n in (3, 5, 8):
        base = [vote(g[:n], lambda r: 1) for g in groups]
        for w, f in ways.items():
            s = [f(g, n) for g in groups]
            print(f"best of {n}: {w:34} {100 * statistics.mean(s):.1f}%   against a plain vote {points([a - b for a, b in zip(s, base)])}")
    by = collections.defaultdict(list)
    for g in groups:
        by[g[0]["id"].split(":")[0]].append(g)
    print("kind: one try, vote of 8, Lean-weighted vote of 8, share of answers with checkable steps")
    for k, gs in sorted(by.items()):
        print(f"  {k:24}", *(round(100 * statistics.mean(ways[w](g, 8) for g in gs)) for w in ("one try", "vote", "vote, proved steps count more")),
              round(100 * statistics.mean(r["steps"] > 0 for g in gs for r in g)))
    ok_bad = [r for r in rows if r["right"] and r["bad"]]
    for r in random.Random(1).sample(ok_bad, min(12, len(ok_bad))):
        print("RIGHT ANSWER, FALSE STEP", r["id"], [c for c in claims(r["text"], puzzle(r["id"])[1]["question"]) if not c[1]][:2])
    with open(FILE.replace(".json", "-checked.json"), "w") as f:
        json.dump(rows, f)
