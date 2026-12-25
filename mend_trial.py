"""Does putting the first false step right lead the model to the right answer? Takes first tries saved by compare2.py that have a
false step, and lets the model carry on (a) from the corrected step and (b), as a control, from the same place without the
correction. Runs on the processor only, at low priority. Usage: mend_trial.py [model.gguf] [puzzles]"""
import json, os, random, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import mine
from proof import claims, mend
from proof_trial import points
from puzzles import puzzle, right

PORT, SLOTS = 8096, 4


def carry_on(tok, prompt, text, temperature, seed):
    ids = tok(prompt + text, add_special_tokens=False).input_ids
    room = mine.LIMIT - len(tok(text, add_special_tokens=False).input_ids)
    if room <= 0:
        return text, False
    body = {"prompt": ids, "n_predict": room, "temperature": temperature, "seed": seed, "top_k": 64 if temperature else 1, "top_p": 0.95,
            "samplers": ["top_k", "top_p", "temperature"], "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    return text + out["content"], out["stop_type"] == "eos"


def finish(tok, prompt, text, seed, most=8):
    """Checks after every go, and mends again if a later step is false."""
    done, mends = True, 0
    while mends < most and (m := mend(text)):
        text, done = carry_on(tok, prompt, m[0], 0, seed)
        mends += 1
    return text, done, mends


if __name__ == "__main__":
    model, n = sys.argv[1], int(sys.argv[2])
    with open(os.path.join(mine.RUN, "answers-14400-checked.json")) as f:
        first = json.load(f)[::8]
    first = random.Random(5).sample(first, n)
    tok = mine.AutoTokenizer.from_pretrained(mine.BASE)
    hit = [r for r in first if mend(r["text"])]
    print(f"{n} puzzles, one try each: {sum(r['right'] for r in first)} right; {len(hit)} have a step to mend ({sum(r['right'] for r in hit)} of those right anyway)", flush=True)
    t = time.time()
    with open(os.path.join(mine.RUN, "mend.log"), "w") as log:
        srv = subprocess.Popen([os.path.join(mine.TOOLS, "cuda", "llama-server.exe"), "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "0",
                                "-t", "6", "--parallel", str(SLOTS), "-c", str(SLOTS * 1024), "--cache-ram", "0", "--kv-unified"], stdout=log, stderr=log,
                               creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).close()
                break
            except OSError:
                time.sleep(1)

        def both(k):
            r = hit[k]
            prompt = mine.prompts(tok, [r["id"]])[0]
            fixed, done, mends = finish(tok, prompt, r["text"], k)
            start = mend(r["text"])[0]
            same = os.path.commonprefix([start, r["text"]])
            again, done2 = carry_on(tok, prompt, same[:max(same.rfind(c) for c in "=≈\n") + 1], 0.8, k)
            return {"id": r["id"], "was": r["right"], "mended": bool(done and right(r["id"], fixed)), "retried": bool(done2 and right(r["id"], again)), "mends": mends, "text": fixed, "before": r["text"]}
        with ThreadPoolExecutor(SLOTS) as pool:
            out = list(pool.map(both, range(len(hit))))
    finally:
        srv.kill()
    with open(os.path.join(mine.RUN, "mend-trial.json"), "w") as f:
        json.dump(out, f)
    print(f"{time.time() - t:.0f}s on the processor")
    for name in ("was", "retried", "mended"):
        print(f"  {name:8} right on these {len(out)}: {sum(o[name] for o in out)}")
    now = {o["id"]: o for o in out}
    for name in ("retried", "mended"):
        print(f"all {n}: {name} {100 * sum(now[r['id']][name] if r['id'] in now else r['right'] for r in first) / n:.1f}% from {100 * sum(r['right'] for r in first) / n:.1f}%, change",
              points([(now[r["id"]][name] if r["id"] in now else r["right"]) - r["right"] for r in first]))
    print("mended minus retried, on these:", points([o["mended"] - o["retried"] for o in out]))
    by = {}
    for o in out:
        k = by.setdefault(o["id"].split(":")[0], [0, 0, 0, 0])
        for i, v in enumerate((1, o["was"], o["retried"], o["mended"])):
            k[i] += v
    print("kind: cases, right before, retried, mended", by)
