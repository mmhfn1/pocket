"""The 24 December evening comparison: why did training stall, and what gets it moving? Every version starts from the same
champion, learns from one shared pool of its answers and sits the same exam. The best one then sits a second, fresh exam, since
the best of several always looks better than it is. Results are in run/<base>/compare2.jsonl.
Kept as the record: mine.py has since taken on the winning way, so running this again would not repeat it.

    .venv/Scripts/python compare2.py            carries on where it stopped
"""
import gzip, json, os, shutil, statistics, subprocess, sys, time
import mine
from mine import *
from puzzles import slips

OLD, HALF = PRACTICE[:21], 0.5
NEW = PRACTICE[21:]
path = lambda n: os.path.join(RUN, n)


def mix(old, new, share_, out):
    """A version part of the way from add-on old to add-on new."""
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM
    a, b = (load_file(os.path.join(d, "adapter_model.safetensors")) for d in (old, new))
    shutil.copytree(new, out, dirs_exist_ok=True)
    save_file({k: a[k] + share_ * (b[k] - a[k]) for k in a}, os.path.join(out, "adapter_model.safetensors"), {"format": "pt"})
    torch.cuda.set_per_process_memory_fraction(VRAM)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0}), out)
    model.merge_and_unload().save_pretrained(out + ".whole")
    for f in os.listdir(BASE):
        if f.endswith((".json", ".jinja", ".txt")) and f != "model.safetensors.index.json":
            shutil.copy(os.path.join(BASE, f), out + ".whole")
    small_file(out + ".whole", out + ".gguf")
    shutil.rmtree(out + ".whole")


def kept(name, make_):
    """Work already done is read back, so a stop costs one step at most."""
    if not os.path.exists(path(name)):
        value = make_()
        with gzip.open(path(name + ".tmp"), "wt", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(path(name + ".tmp"), path(name))
    with gzip.open(path(name), "rt", encoding="utf-8") as f:
        return json.load(f)


def edge(a, b, reps=2000):
    """Points gained by b over a on the same puzzles, with the 95% range."""
    d, rng = [y[0] - x[0] for x, y in zip(a, b)], random.Random(0)
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(reps))
    return "%+.1f (%+.1f to %+.1f)" % tuple(100 * x for x in (statistics.mean(d), means[50], means[-51]))


def main():
    with open(path("state.json"), encoding="utf-8") as f:
        state = json.load(f)
    champ, levels = state["champion"], {**dict.fromkeys(PRACTICE, 0), **state["levels"]}
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    live(round="test", recipe=START, champion=champ, base=NAME, by="test", misses=state["misses"], round_started=time.time(), levels=levels, used=USED, trained=0, pairs=[])
    held = [puzzle(p["id"])[1]["question"] for p in make(50, 1)]
    ask = lambda ids: [puzzle(p)[1]["question"] for p in ids]
    parts = lambda seed, avoid: {"old": fresh(500, seed, levels, avoid, OLD), "new": fresh(270, seed, levels, avoid, NEW), "guard": fresh(480, seed, {}, avoid, GUARD)}
    first = parts(91_000_000, state["trained"] + held)
    second = parts(92_000_000, state["trained"] + held + ask(sum(first.values(), [])))
    unseen = fresh(800, 93_000_000, {}, held + [puzzle(p)[1]["question"] for p in LOCKED], UNSEEN)  # reported, never chosen by
    dig = fresh(1800, 91_010_000, levels, held + ask(sum(first.values(), []) + sum(second.values(), [])))
    tries = [p for p in dig for _ in range(8)]

    def dug():
        b, out = Brain(path(champ + ".gguf")), []
        for k in range(0, len(tries), 1800):  # in blocks: this is the slow part
            out += kept(f"compare2-dug-{k}.gz", lambda: answer(b, tok, tries[k:k + 1800], 0.8, seed=900 + k, stage=f"test: digging, part {k // 1800 + 1} of 8"))
        b.close()
        return out
    got = kept("compare2-dug.gz", dug)

    def sit(name, sheet, label):
        def go():
            b = Brain(path(name + ".gguf"))
            try:
                return exam(b, tok, sheet, f"test: exam, {label}")
            finally:
                b.close()
        return kept(f"compare2-{label}.gz".replace(" ", "-"), go)

    all_ = list(zip(tries, got))
    is_old = lambda p: p.split(":")[0] in OLD
    old_ids = [p for p in dig if is_old(p)]
    some = {"600": set(old_ids[:600]), "1260": set(old_ids[:1260]), "wide": set(dig[:1260])}
    clean = {}
    for k, (p, g) in enumerate(all_):
        if g[3] and right(p, g[0]):
            clean[k] = slips(g[0])
    print("right answers with sums shown", sum(s > 0 for s, _ in clean.values()), "of", len(clean), "| with a wrong sum", sum(w > 0 for _, w in clean.values()), flush=True)
    bad = [slips(g[0]) for k, (p, g) in enumerate(all_) if k not in clean]
    print("wrong answers with sums shown", sum(s > 0 for s, _ in bad), "of", len(bad), "| with a wrong sum", sum(w > 0 for _, w in bad), flush=True)

    def pairs(ids, careful=False):
        use = [(p, g) for k, (p, g) in enumerate(all_) if p in ids and not (careful and k in clean and clean[k][1])]
        return choose(*zip(*use))
    arms = {"as now": pairs(some["600"]), "more puzzles": pairs(some["1260"]), "wider": pairs(some["wide"]), "wider, checked steps": pairs(some["wide"], True)}

    sheet = sum(first.values(), [])
    cut = lambda marks: (marks[:500], marks[500:770], marks[770:])
    base, was = sit("base", sheet, "base"), sit(champ, sheet, "champion")
    rows = {}

    def tell(name, marks, n=0, ref=was):
        o, w, g = cut(marks)
        ro, rw, rg = cut(ref)
        ok = better(ro + rw, o + w, rg, g)
        rec = {"way": name, "pairs": n, "practised": round(share(o), 3), "new kinds": round(share(w), 3), "guard": round(share(g), 3),
               "all": round(share(marks), 3), "tokens": round(statistics.mean(m[2] for m in marks)), "gain all": edge(ref, marks),
               "gain old": edge(ro, o), "gain new": edge(rw, w), "gain guard": edge(rg, g), "accepted": ok}
        append("compare2.jsonl", rec)
        print(json.dumps(rec), flush=True)
        rows[name] = rec
    tell("base", base)
    tell("champion", was)
    for name, learnt in arms.items():
        arm = "arm-" + name.replace(" ", "-").replace(",", "")
        if not os.path.exists(path(arm + ".gguf")):
            learn(learnt, START, 900, path(champ), path(arm))
        if not os.path.exists(path(arm + "-half.gguf")):
            subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), path(champ), path(arm), str(HALF), path(arm + "-half")], check=True, stdout=subprocess.DEVNULL, env={**os.environ, "BASE_MODEL": NAME})
        tell(name, sit(arm, sheet, name), len(learnt))
        tell(name + ", half", sit(arm + "-half", sheet, name + ", half"), len(learnt))
    ways = [n for n in rows if n not in ("base", "champion")]
    best = max(ways, key=lambda n: rows[n]["all"])
    file = "arm-" + best.replace(" ", "-").replace(",", "")
    print("best on the first exam:", best, flush=True)
    sheet2 = sum(second.values(), []) + unseen
    marks = {n: sit(f, sheet2, "second exam, " + n) for n, f in (("base", "base"), ("champion", champ), ("best", file))}
    for n in ("champion", "best"):
        for ref in ("base", "champion")[:2 if n == "best" else 1]:
            a, b = marks[ref], marks[n]
            rec = {"second exam": n, "against": ref, "way": best, "right": round(share(b[:1250]), 3), "was": round(share(a[:1250]), 3), "practised": edge(a[:500], b[:500]),
                   "new kinds": edge(a[500:770], b[500:770]), "guard": edge(a[770:1250], b[770:1250]), "never seen": edge(a[1250:], b[1250:]),
                   "never seen right": [round(share(a[1250:]), 3), round(share(b[1250:]), 3)], "all": edge(a, b), "accepted": better(a[:770], b[:770], a[770:1250], b[770:1250])}
            append("compare2.jsonl", rec)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mix(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
    else:
        main()
