"""Endless reasoning puzzles marked by code, from reasoning-gym. Runs on the PC.

    python puzzles.py make --each 4 > problems.json     # copy to the mini PC, then: python bench.py think <models>
    python puzzles.py score results-think.jsonl         # marks the answers and prints the league table
"""
import argparse, ast, dataclasses, fractions, functools, json, os, re, statistics, sys, types

for unused in ("pycosat", "cellpylib"):  # needed only by zebra puzzles and the game of life; neither installs easily everywhere
    sys.modules.setdefault(unused, types.ModuleType(unused))
import reasoning_gym
from reasoning_gym.cognition.number_sequences import PatternRule
from reasoning_gym.factory import CURRICULA, create_curriculum

_apply = PatternRule.apply


def _bounded(self, sequence, position):
    """Repeated squaring can grow numbers of millions of digits and hang. The library drops any sequence with a term above
    1,000 and already handles OverflowError the same way, so giving up early changes no puzzle."""
    term = _apply(self, sequence, position)
    if abs(term) > 10**12:
        raise OverflowError
    return term


PatternRule.apply = _bounded

# Marking regenerates each puzzle from its seed, so only types that repeat exactly belong here (list_functions does not).
TASKS = ("countdown", "knights_knaves", "family_relationships", "number_sequence", "simple_equations",
         "calendar_arithmetic", "basic_arithmetic", "leg_counting", "time_intervals", "gsm_symbolic")

# One right answer each, so they are marked by comparing text: some of the library's own markers run the answer as code
EXACT = ("aiw", "bitwise_arithmetic", "color_cube_rotation", "complex_arithmetic", "count_bits", "count_primes", "number_filtering",
         "number_sorting", "prime_factorization", "rotten_oranges", "spell_backward", "string_insertion", "word_sequence_reversal")


@functools.lru_cache(200)
def dataset(task, seed, level=None):
    """level None is the library's default; 0 and up follow its own curriculum (gsm_symbolic has none)."""
    conf = {}
    if level is not None and task in CURRICULA:
        c = create_curriculum(task)
        c.set_global_level(level)
        conf = dataclasses.asdict(c.generate_configuration())
    return reasoning_gym.create_dataset(task, **{**conf, "seed": seed, "size": 1000})


@functools.lru_cache(1)
def gsm8k():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gsm8k-test.jsonl"), encoding="utf-8") as f:
        return [{"question": r["question"], "answer": r["answer"].split("####")[1].strip().replace(",", "")} for r in map(json.loads, f)]


@functools.lru_cache(5000)
def puzzle(pid):
    """An id is task:seed:number, plus :level when it isn't the default difficulty."""
    task, seed, i, *level = pid.split(":")
    if task == "gsm8k":  # a standard outside test, see study.py
        return None, gsm8k()[int(i)]
    d = dataset(task, int(seed), int(level[0]) if level else None)
    return d, d[int(i)]


def make(each, seed):
    return [{"id": f"{t}:{seed}:{i}", "question": dataset(t, seed)[i]["question"]} for i in range(each) for t in TASKS]


def final_answer(text):
    """What follows the last 'Answer:', or the last line; without the markdown and LaTeX small models add."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    after = re.split(r"answer\W{0,4}[:=]", text, flags=re.I)[-1].strip(" *\n") if re.search(r"answer\W{0,4}[:=]", text, re.I) else ""
    line = boxed[-1] if boxed else after.splitlines()[0] if after else (text.splitlines() or [""])[-1]
    return line.strip(" *$`").rstrip(".").strip(" *$`")


def plain(text):
    """Only what matters in an answer: its words and numbers, in order. 4.0 is 4; quotes, brackets and commas are layout."""
    words = re.findall(r"[+-]?\d+(?:\.\d+)?(?![\w])|\w+|[-+/#]", str(text).lower().replace("×", " ").replace("*", " "))
    return [re.sub(r"^\+|\.0+$", "", w) if len(w) > 1 else w for w in words]


def right(pid, text):
    d, entry = puzzle(pid)
    if pid.startswith("gsm8k:"):  # the last number in the final answer, whatever unit surrounds it
        said = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", final_answer(text)))
        return bool(said) and float(said[-1]) == float(entry["answer"])
    if pid.split(":")[0] in EXACT:
        said = final_answer(text)
        return bool(said) and plain(said) == plain(entry["answer"])
    said = re.sub(r"(?<=\d),(?=\d{3})", "", final_answer(text))
    tries = {said, said + ".", *(x.strip() for x in said.split("="))}  # "x = 13" is the same answer as "13"
    if pid.startswith("countdown"):  # its marker runs the answer as Python, so only short plain arithmetic may reach it
        tries = {t for t in tries if len(t) < 200 and re.fullmatch(r"[\d\s+\-*/().]+", t) and "**" not in t and "//" not in t}
    return any(t and d.score_answer(t, entry) >= 0.99 for t in tries)


def _sum(node):
    """The value of plain arithmetic, exactly. Anything else raises."""
    if isinstance(node, ast.BinOp):
        a, b = _sum(node.left), _sum(node.right)
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b}[type(node.op)]()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_sum(node.operand)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return fractions.Fraction(str(node.value))
    raise ValueError


def slips(text):
    """(sums worked out in the text, how many are wrong). Only plain sums like 98 * 13 = 1274; rounding is forgiven."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", re.sub(r"\\times|\\cdot|×", "*", text).replace("÷", "/").replace("−", "-"))
    seen = wrong = 0
    for m in re.finditer(r"(?<![\w.+\-*/^=)(%])[ ]*((?:[-(]*\d[\d.]*[ )]*[+\-*/][ ]*)+[-(]*\d[\d.]*\)*) *= *(-?\d+(?:\.(\d+))?)(?![\w^(]| *[+\-*/(^]| *R| *rem)", text):
        left, said, places = m[1], fractions.Fraction(m[2]), len(m[3] or "")
        if re.search(r"[+\-*/^(]\s*$", text[:m.start()]) or len(left) > 200:  # the tail end of something longer
            continue
        try:
            true = _sum(ast.parse(left.strip(), mode="eval").body)
        except (SyntaxError, ValueError, KeyError, ZeroDivisionError):
            continue
        seen += 1
        wrong += abs(true - said) >= fractions.Fraction(1, 10**places) if true.denominator > 1 else true != said
    return seen, wrong


def table(rows):
    out = []
    for m, mode in sorted({(r["model"], r["mode"]) for r in rows}):
        rs = [r for r in rows if (r["model"], r["mode"]) == (m, mode)]
        ok = [bool(r["text"]) and right(r["id"], r["text"]) for r in rs]
        secs = [r["ms"] / 1000 for r in rs if not r["shared"] and not r["err"]]  # only calls with the CPU to themselves
        acc = sum(ok) / len(ok)
        out.append({"model": m, "mode": mode, "puzzles": len(rs), "right%": round(100 * acc),
                    "sec": round(statistics.mean(secs), 1) if secs else None,
                    "tokens": round(statistics.mean(r["gen_n"] or 0 for r in rs)),
                    "right/min": round(60 * acc / statistics.mean(secs), 2) if secs else None,
                    "cut off": sum(r["cut"] for r in rs), "mem_mb": max(r["mem_mb"] or 0 for r in rs)})
    return sorted(out, key=lambda r: -(r["right/min"] or 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["make", "score"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--each", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.what == "make":
        json.dump(make(a.each, a.seed), sys.stdout)
    else:
        t = table([json.loads(l) for l in open(a.file, encoding="utf-8")])
        print(" | ".join(t[0]))
        for r in t:
            print(" | ".join(str(v) for v in r.values()))
