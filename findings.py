"""The study's analysis, written before its first run. Prints every planned comparison, wanted or not.

    .venv/Scripts/python findings.py            the confirmatory runs (seeds 2 to 4)
    .venv/Scripts/python findings.py --pilot    seed 1 alone, which decides nothing
"""
import argparse, json, os, random, statistics

import study
from puzzles import right

# How often each kind's answers held a false step that could be caught, in 3,600 answers by Granite saved before the study
GROUPS = {
    "lean only": ("fraction_simplification", "count_bits", "simple_equations", "calendar_arithmetic"),  # Lean at least 30 points more than sums
    "both": ("bitwise_arithmetic", "decimal_arithmetic", "simple_geometry", "products", "countdown", "decimal_chain_sum", "basic_arithmetic",
             "time_intervals", "chain_sum"),  # both at least 14%
    "neither": ("knights_knaves", "family_relationships", "binary_alternation", "largest_island", "maze", "path_star", "aiw", "count_primes",
                "spell_backward", "string_insertion", "word_sequence_reversal", "rotten_oranges"),  # both under 1%
    "few": ("gsm_symbolic", "number_sequence", "number_filtering", "leg_counting", "acre")}  # 3 to 7%, or not measured (acre)
GROUPS["checkable"] = GROUPS["lean only"] + GROUPS["both"]
GROUPS["practised"] = tuple(k for g in ("lean only", "both", "neither", "few") for k in GROUPS[g])
GROUPS["never practised"] = ("lcm", "number_format", "power_function", "syllogism", "color_cube_rotation", "complex_arithmetic", "number_sorting", "prime_factorization",
                             "coin_flip", "gcd", "base_conversion", "letter_counting")
GROUPS["gsm8k"] = ("gsm8k",)
# name, (version, against, on these kinds), minus the same on (these kinds)
PRIMARY = [("P1 Lean helps more where steps can be checked", ("lean", "none", "checkable"), ("lean", "none", "neither")),
           ("P2 Lean beats plain sums where only Lean can see", ("lean", "sums", "lean only"), ("lean", "sums", "both"))]
OTHER = [(f"{a} minus {b}, {g}", (a, b, g), None) for g in ("practised", "lean only", "both", "neither", "few", "never practised", "gsm8k") for a, b in (("lean", "none"), ("sums", "none"), ("lean", "sums"))]


def load(seeds, n=study.ROUNDS):
    """{(model, seed): {version: {puzzle: right?}}} for complete sets of three only."""
    out = {}
    for m in study.MODELS:
        for s in seeds:
            files = {a: os.path.join(study.folder(m, a, s), f"exam-{n}.json.gz") for a in study.ARMS}
            if all(map(os.path.exists, files.values())):
                out[m, s] = {a: {p: bool(g[3] and right(p, g[0])) for p, g in study.kept(f)} for a, f in files.items()}
    return out


def gap(sets, picks, a, b, group):
    """Average over models of (a minus b), in points. picks: {model: [seeds]} and {kind: [puzzles]}."""
    seeds, puzzles = picks
    ids = [p for k in GROUPS[group] for p in puzzles.get(k, ())]
    return 100 * statistics.mean(statistics.mean(statistics.mean(sets[m, s][a][p] - sets[m, s][b][p] for p in ids) for s in ss) for m, ss in seeds.items())


def test(sets, main, minus, reps=2000):
    """(points, 95% range, two-sided p). Seeds are redrawn within each model and puzzles within each kind, keeping them paired."""
    seeds, puzzles, rng = {}, {}, random.Random(0)
    for m, s in sets:
        seeds.setdefault(m, []).append(s)
    for p in next(iter(sets.values()))["none"]:
        puzzles.setdefault(p.split(":")[0], []).append(p)
    need = GROUPS[main[2]] + (GROUPS[minus[2]] if minus else ())
    puzzles = {k: v for k, v in puzzles.items() if k in need}
    value = lambda picks: gap(sets, picks, *main) - (gap(sets, picks, *minus) if minus else 0)
    draw = sorted(value(({m: rng.choices(s, k=len(s)) for m, s in seeds.items()}, {k: rng.choices(v, k=len(v)) for k, v in puzzles.items()})) for _ in range(reps))
    p = 2 * min(sum(d <= 0 for d in draw), sum(d >= 0 for d in draw)) / reps
    return value((seeds, puzzles)), draw[int(reps * .025)], draw[int(reps * .975)], min(1, max(p, 1 / reps))


def report(seeds, reps=2000):
    sets = load(seeds)
    out = {"sets": sorted(f"{m} seed {s}" for m, s in sets), "primary": [], "other": []}
    if sets:
        out["primary"] = [(name, *test(sets, a, b, reps)) for name, a, b in PRIMARY]
        out["other"] = [(name, *test(sets, a, b, reps)) for name, a, b in OTHER]
        low, high = sorted(out["primary"], key=lambda r: r[4])  # Holm: the smaller p must be under .025, and then the other under .05
        out["holds"] = [low[0]] * (low[4] < .025) + [high[0]] * (low[4] < .025 and high[4] < .05)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    r = report((1,) if a.pilot else (2, 3, 4), a.reps)
    print("PILOT, decides nothing" if a.pilot else "CONFIRMATORY", "| complete sets of three:", r["sets"] or "none yet")
    for part in ("primary", "other"):
        for name, x, lo, hi, p in r[part]:
            print(f"  {name:52} {x:+6.1f} points ({lo:+.1f} to {hi:+.1f})  p {p:.3f}")
    if r["primary"]:
        print("primary predictions that hold after correction:", r["holds"] or "none")
