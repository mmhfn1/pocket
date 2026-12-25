"""The check promised in the plan before the study began: would a version still do as well if it had room to finish?

For every model with more than 5% of its starting answers cut off at 400 tokens, the start and each version's last round sit the
practised part of the exam again with 1,200. Each is a line in run/study/longer.jsonl. Reported beside the main result, never instead.

    .venv/Scripts/python longer.py                 all still to do; only when study.py is not running, as both need the card
"""
import functools, os, shutil, socket, statistics, subprocess, sys

import link, study

ROOM, TOGETHER = 1200, 22  # even the 22 longest questions (423 tokens on average) with 1,200 to answer fit in the memory the engine is given


def cut(rec):
    return rec["round"] == 0 and rec["practised"]["finished"] < .95


def todo(results, had):
    """Starts and last rounds of the models that qualify, in the order they were run, without those already done."""
    models = {r["model"] for r in results if cut(r)}
    done = {(r["model"], r["arm"], r["seed"]) for r in had}
    jobs = [(r["model"], r["arm"], r["seed"]) for r in results if r["model"] in models and r["round"] in (0, study.ROUNDS)]
    return [j for j in dict.fromkeys(jobs) if j not in done]


def rebuild(addon, out):
    """The compressed file of a finished round, made the way mine.train and mine.learn made it. The study keeps only add-ons."""
    import mine, torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    whole = out + ".whole"
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(mine.BASE, dtype=torch.bfloat16, device_map={"": 0}), addon)
    model.merge_and_unload().save_pretrained(whole)
    del model
    torch.cuda.empty_cache()
    for f in os.listdir(mine.BASE):
        if f.endswith((".json", ".jinja", ".txt")) and f != "model.safetensors.index.json":
            shutil.copy(os.path.join(mine.BASE, f), whole)
    mine.small_file(whole, out)
    shutil.rmtree(whole)


def run(arm, seed):
    import mine
    from puzzles import right
    gguf = os.path.join(mine.RUN, "base.gguf" if arm == "base" else "longer.gguf")
    if arm != "base":
        study.wait_for_room(24 * mine.VRAM + 2)
        rebuild(os.path.join(mine.RUN, f"round-{study.ROUNDS}"), gguf)
    with socket.socket() as s:
        if not s.connect_ex(("127.0.0.1", mine.PORT)):  # its answers would be taken for this version's
            raise RuntimeError("another model is already answering on this port: is study.py still running?")
    pids, brain = study.exam_ids()["practised"], study.start(gguf)
    try:
        brain.ask, mine.AT_ONCE = functools.partial(brain.ask, room=ROOM), TOGETHER
        got = mine.answer(brain, mine.tokenizer(), pids, stage="exam with room to finish")
    finally:
        brain.close()
    study.keep(os.path.join(mine.RUN, "exam-longer.json.gz"), list(zip(pids, got)))
    marks, kinds = [bool(g[3] and right(p, g[0])) for p, g in zip(pids, got)], {}
    for p, m in zip(pids, marks):
        kinds.setdefault(p.split(":")[0], []).append(m)
    study.note("longer.jsonl", {"model": mine.NAME, "arm": arm, "seed": seed, "room": ROOM, "n": len(pids), "right": round(statistics.mean(marks), 4),
                                "tokens": round(statistics.mean(g[2] for g in got), 1), "finished": round(statistics.mean(g[3] for g in got), 4),
                                "kinds": {k: [sum(v), len(v)] for k, v in kinds.items()}})
    if arm != "base":
        os.remove(gguf)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        run(sys.argv[2], int(sys.argv[3]))
    else:
        rows = lambda name: link.rows(os.path.join(study.STUDY, name))
        for model, arm, seed in todo(rows("results.jsonl"), rows("longer.jsonl")):
            env = {**os.environ, "BASE_MODEL": model, "RUN_NAME": os.path.relpath(study.folder(model, arm, seed), os.path.join(study.HERE, "run"))}
            subprocess.run([sys.executable, "-W", "ignore", "-u", os.path.abspath(__file__), model, arm, str(seed)], check=True, env=env)
