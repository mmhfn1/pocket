"""The non-stop trainer. Each round: dig up fresh puzzles, try each several times, learn from pairs of its own
answers (right against wrong, short against rambling), then sit a fresh exam. The new version replaces the old one only if it
is measurably more often right, or measurably quicker and no less right.

    .venv/Scripts/python mine.py                run until stopped (Ctrl+C, or create a file called STOP)
    .venv/Scripts/python mine.py --rounds 1     run a set number of rounds

Everything is saved after each round, so it can be stopped and started at any time. The model learns only from its own
answers, marked by code. When it stops improving, the training recipe changes: at random, or by asking whatever command
PROPOSER names (e.g. PROPOSER="claude -p" now, "ollama run qwen3.5" later). A proposer only ever sets numbers in RANGES.
"""
import argparse, ctypes, glob, json, os, random, re, shutil, statistics, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ["USE_HUB_KERNELS"], os.environ["HF_HUB_OFFLINE"] = "0", "1"  # never fetch models or add-on code mid-run
import link, report
from bench import MODES
from proof import claims, mend, prove
from puzzles import TASKS, make, puzzle, right

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.environ.get("BASE_MODEL", "granite")  # a folder in models/; each base keeps its own history in run/
BASE, RUN = os.path.join(HERE, "models", NAME), link.RUN
RULE, LIMIT = MODES["think"]
READ, WRITE = 38.0, 15.0  # tokens a second on the mini PC (Qwen3.5 0.8B, first trial); turns token counts into its time
RANGES = {"lr": (1e-5, 1e-3), "tries": (2, 16), "temperature": (0.3, 1.2), "epochs": (1, 3), "puzzles": (100, 2400)}
START = {"lr": 3e-5, "tries": 8, "temperature": 0.8, "epochs": 1, "puzzles": 1260}  # best found in compare.py and compare2.py
WARM = 70  # degrees where naps begin; they grow with the heat, so the card settles in the mid to high 70s. Its own limit is 83
WEIGHTS = sum(os.path.getsize(f) for f in glob.glob(os.path.join(BASE, "*.safetensors"))) / 1e9


def share_of_card(weights):
    """How much of the card training may use. Windows also counts it against the PC's own 28 GB, so more starves other apps. Measured on
    the longest lessons: a small model needs nearly as much on top of its weights as a big one, and the biggest never over 4.4 GB on top."""
    return max(5.5, weights + 2.2 * min(2, max(1, weights / 3.1))) / 24


VRAM = share_of_card(WEIGHTS)
BETA = 0.1  # how firmly pairs push, from the paper
BLEND = 0.5  # share of each round's learning that is kept: whole steps forgot more than they taught (compare2.py)
EXAM, HOLD, AT_ONCE, PORT = 770, 480, 48, 8098
TOOLS = os.path.join(HERE, "tools")
PRACTICE = (*TASKS, "acre", "binary_alternation", "chain_sum", "decimal_arithmetic", "decimal_chain_sum",
            "fraction_simplification", "largest_island", "maze", "path_star", "products", "simple_geometry", "aiw", "bitwise_arithmetic", "count_bits",
            "count_primes", "number_filtering", "rotten_oranges", "spell_backward", "string_insertion", "word_sequence_reversal")
GUARD = ("lcm", "number_format", "power_function", "syllogism", "color_cube_rotation", "complex_arithmetic", "number_sorting",
         "prime_factorization")  # never practised, but in every round's exam to catch forgetting
UNSEEN = ("coin_flip", "gcd", "base_conversion", "letter_counting")  # kinds it never trains on: is it smarter, or just drilled?
LOCKED = [p["id"] for p in make(50, 1)] + [f"{t}:1:{i}" for t in UNSEEN for i in range(50)]


# ---------- being gentle ----------

def fullscreen():
    """True while a game, film or presentation fills the screen."""
    if os.name != "nt":
        return False
    s = ctypes.c_int()
    ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(s))
    return s.value in (2, 3, 4)


def gpu_temp():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                  capture_output=True, text=True, check=True, timeout=20).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 80  # can't tell, so ease off


class Rest:
    """Called between steps of work. Adds a short nap after each, longer the warmer the card is, and waits while the screen
    is taken."""
    last, looked, share, paused = 0, 0, 0.0, 0.0

    def __call__(self):
        t0 = time.time()
        if t0 - Rest.looked > 2:
            t = gpu_temp()
            Rest.share = 0.07 * max(0, t - WARM) + 0.5 * max(0, t - 80)  # nap length / work time
            while fullscreen():
                time.sleep(15)
            Rest.looked = time.time()
        time.sleep(min(10.0, Rest.share * max(0.0, t0 - Rest.last)) if Rest.last else 0)
        Rest.last = time.time()
        Rest.paused += Rest.last - t0


rest, gate_lock = Rest(), threading.Lock()


def gate():
    """Called before each question is sent. Holds new ones back while the card is hot or the screen is taken; those already
    being answered finish one by one, so the load fades instead of dropping."""
    with gate_lock:
        t0 = time.time()
        if t0 - Rest.looked > 2:
            while gpu_temp() >= 78:
                time.sleep(0.5)
            while fullscreen():
                time.sleep(15)
            Rest.looked = time.time()
            Rest.paused += Rest.looked - t0


# ---------- the model ----------

class Brain:
    # 768 words of memory per question: the longest puzzle is about 350 and the longest answer 400
    """One version of the model, as the exact file the mini PC runs, answering many puzzles at once on the graphics card."""

    def __init__(self, gguf):
        self.url, note = f"http://127.0.0.1:{PORT}", os.path.join(RUN, "server.pid")
        if os.path.exists(note):  # left behind if an earlier run was killed
            with open(note) as f:
                subprocess.run(["taskkill", "/F", "/FI", f"PID eq {int(f.read())}", "/FI", "IMAGENAME eq llama-server.exe"], capture_output=True)
        with open(os.path.join(RUN, "server.log"), "w") as log:
            self.proc = subprocess.Popen([os.path.join(TOOLS, "cuda", "llama-server.exe"), "-m", gguf, "--host", "127.0.0.1",
                                          "--port", str(PORT), "-ngl", "99", "--parallel", str(AT_ONCE), "-c", str(AT_ONCE * 768),
                                          "--cache-ram", "0", "--kv-unified"],  # without this, build b13683 turns answers into "!!!!"
                                         stdout=log, stderr=log)
        with open(note, "w") as f:
            f.write(str(self.proc.pid))
        for _ in range(120):
            try:
                urllib.request.urlopen(self.url + "/health", timeout=5).close()
                return
            except OSError:
                if self.proc.poll() is not None:
                    break
                time.sleep(1)
        self.close()
        raise OSError("the model server did not start, see server.log")

    def ask(self, ids, temperature, seed, room=LIMIT):
        gate()
        body = {"prompt": ids, "n_predict": room, "temperature": temperature, "seed": seed,
                "samplers": ["top_k", "top_p", "temperature"], "top_k": 64 if temperature else 1, "top_p": 0.95,  # no top_k = 6x slower
                "cache_prompt": False}
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for left in range(4, -1, -1):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = json.load(r)
                break
            except urllib.error.HTTPError:
                raise
            except OSError:  # Windows runs out of socket buffers for a moment; the same question with the same seed is asked again
                if not left or self.proc.poll() is not None:
                    raise
                time.sleep(5)
        return out["content"], len(ids), out["tokens_predicted"], out["stop_type"] == "eos"

    def close(self):
        self.proc.kill()
        self.proc.wait(30)


def tokenizer():
    from transformers import AutoTokenizer  # not installed on the mini PC, which borrows the rest of this file
    return AutoTokenizer.from_pretrained(BASE, padding_side="left")


def closing(tok):
    """The word the model itself ends an answer with, which is not always the one its tokenizer calls the end."""
    said = tok.apply_chat_template([{"role": "user", "content": "a"}, {"role": "assistant", "content": "@@"}], tokenize=False)
    return tok(said.split("@@")[-1], add_special_tokens=False).input_ids[0]


def prompts(tok, pids):
    return [tok.apply_chat_template([{"role": "user", "content": f"{puzzle(p)[1]['question']}\n\n{RULE}"}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for p in pids]


LIVE, USED = {}, {"read": 0, "wrote": 0}  # what the dashboard shows now; tokens used this round


def live(**now):
    """For monitor.py. Showing progress must never be able to stop the training."""
    LIVE.update(now, at=time.time())
    try:
        save("live.json", LIVE)
    except OSError:  # Windows refuses while the page is reading it; the next one gets through
        pass


def sample(pid, text, wrote, done):
    entry = puzzle(pid)[1]
    return {"puzzle": pid, "question": entry["question"], "answer": text, "wanted": str(entry["answer"]), "tokens": wrote,
            "right": done and right(pid, text)}


def answer(brain, tok, pids, temperature=0, seed=0, stage="exam"):
    """[(text, tokens read, tokens written, finished)] in the order given."""
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts(tok, pids)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        got, shown = [], 0
        live(stage=stage, done=0, total=len(ids), started=time.time(), stage_read=0, stage_wrote=0, samples=[])
        for g in pool.map(lambda k: brain.ask(ids[k], temperature, seed * 100_003 + k), range(len(ids))):
            got.append(g)
            USED["read"] += g[1]
            USED["wrote"] += g[2]
            if time.time() - shown > 1 or len(got) == len(ids):
                shown = time.time()
                live(done=len(got), stage_read=sum(x[1] for x in got), stage_wrote=sum(x[2] for x in got), used=USED,
                     samples=[sample(p, t, w, d) for p, (t, _, w, d) in list(zip(pids, got))[-3:]])
    if sum("!!!!!!!!" in g[0] for g in got) > len(got) / 50:
        raise RuntimeError("the engine is writing garbage, so its scores mean nothing")  # stop rather than learn from it
    return got


def small_file(folder, out):
    """Turns a trainable model folder into the compressed file llama.cpp runs, here and on the mini PC."""
    big = out + ".f16"
    env = {**os.environ, "PYTHONPATH": os.path.join(TOOLS, "llama.cpp", "gguf-py")}
    done = subprocess.run([sys.executable, os.path.join(TOOLS, "llama.cpp", "convert_hf_to_gguf.py"), folder, "--outtype", "f16",
                           "--outfile", big], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError("the converter failed: " + done.stderr[-600:])
    subprocess.run([os.path.join(TOOLS, "cuda", "llama-quantize.exe"), big, out, "Q4_0"], check=True, capture_output=True)
    os.remove(big)


def flawed(tries, got):
    """The numbers of the answers whose working has a step that Lean proves false, and how many steps it checked."""
    steps = [claims(g[0], puzzle(p)[1]["question"]) for p, g in zip(tries, got)]
    try:
        sure = prove([c for s in steps for c in s])
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:  # no proof, no verdict; the round goes on without
        print("Lean could not check this round:", type(e).__name__, str(e)[-200:], flush=True)
        return set(), 0
    return {k for k, s in enumerate(steps) if any(not c[1] and sure[c] for c in s)}, sum(map(len, steps))


def lessons(brain, tok, tries, got, false, wide=True):
    """[(puzzle, corrected answer, the model's own wrong one, whether that finished)], one per puzzle at most. A wrong answer is
    cut at its first false step, that step is put right, and the model carries on. Only if that leads it to the right answer is
    it a lesson: the two then differ from exactly the step that went wrong."""
    picked = {}
    for k in sorted(false):
        p, (text, _, _, done) = tries[k], got[k]
        if p not in picked and not (done and right(p, text)) and (m := mend(text, wide)):
            picked[p] = (k, m[0])
    ids = [tok(q, add_special_tokens=False).input_ids for q in prompts(tok, picked)]

    def go(item):
        (p, (k, start)), q = item
        text = start
        for _ in range(4):
            had = tok(text, add_special_tokens=False).input_ids
            if len(had) >= LIMIT:
                return None
            more, read, wrote, done = brain.ask(q + had, 0, 0, LIMIT - len(had))
            text += more
            if not (m := mend(text, wide)):
                return (p, text, got[k][0], got[k][3]) if done and right(p, text) else None
            text = m[0]
        return None
    live(stage="correcting false steps", total=0, samples=[])
    with ThreadPoolExecutor(AT_ONCE) as pool:
        return [x for x in pool.map(go, zip(picked.items(), ids)) if x]


def choose(tries, got, false=frozenset(), proved=frozenset()):
    """[(puzzle, better answer, worse answer, whether the worse one finished)] to learn from. A right answer beats the wrong
    ones nearest to it in length, so that length itself is not what gets taught: that made answers so short they went wrong.
    When every try was right, a middling answer beats one that rambles. Puzzles never solved teach nothing, nor do right answers
    whose working has a false step (their numbers are in false): those got there by luck. Right answers with working that was
    checked and holds (in proved) come before those that could not be checked."""
    by, out = {}, []
    for k, (p, (text, _, wrote, done)) in enumerate(zip(tries, got)):
        ok = done and right(p, text)
        if not (ok and k in false):
            by.setdefault(p, []).append((wrote, text, done, ok, k in proved))
    for p, all_ in by.items():
        good, bad = sorted(a for a in all_ if a[3]), [a for a in all_ if not a[3]]
        if not good:
            continue
        good = [a for a in good if a[4]] or good
        best = good[len(good) // 2]
        if bad:
            out += [(p, best[1], b[1], b[2]) for b in sorted(bad, key=lambda b: abs(b[0] - best[0]))[:2]]
        elif good[-1][0] > 1.5 * best[0]:
            out.append((p, best[1], good[-1][1], True))
    return out


def learn(pairs, recipe, seed, addon, out):
    """Runs the training below as its own process, so that all its memory is handed back before the engine starts again: this
    PC has only 28 GB for everything. Returns the average loss and the tokens trained on."""
    job = os.path.join(RUN, "job.json")
    save("job.json", {"pairs": pairs, "recipe": recipe, "seed": seed, "addon": addon, "out": out})
    done = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--learn", job], stdout=subprocess.PIPE,
                          text=True, check=True, env={**os.environ, "BASE_MODEL": NAME})
    said = json.loads(done.stdout.strip().splitlines()[-1])
    Rest.paused += said["paused"]
    live(stage="building the compressed file", total=0, samples=[])
    small_file(out + ".whole", out + ".gguf")
    shutil.rmtree(out + ".whole")
    return said["loss"], said["tokens"]


def push(g, b, was, words):
    """Iterative reasoning preference optimisation (Pang et al. 2024): widen the gap between the better and the worse answer
    from where it was at the start of the round, while still practising the better one."""
    from torch.nn.functional import logsigmoid
    return -logsigmoid(BETA * (g - b - was)) - g / words


def trainable():
    """The base model on the card, ready to learn. Ministral comes only as a model that also takes pictures."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    kind = AutoModelForCausalLM if type(AutoConfig.from_pretrained(BASE)) in AutoModelForCausalLM._model_mapping else AutoModelForImageTextToText
    return kind.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})  # straight to the card


def train(pairs, recipe, seed, addon, out):
    """Carries on training the add-on (LoRA) in folder addon with pairs from choose(); saves it in out, plus the whole model in out.whole.
    All learning lives in that one add-on at full precision and is merged into a fresh copy of the base each time, so rounding
    never builds up. Retraining every weight instead would need more memory than the PC can spare."""
    import torch  # here, not at the top: the main process never needs it, and it is a big one to keep loaded
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = tokenizer()
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(VRAM)
    model = trainable()
    if os.path.isdir(addon):
        model = PeftModel.from_pretrained(model, addon, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.train()
    model.gradient_checkpointing_enable({"use_reentrant": False})  # Qwen3.5's word-by-word layers need over 24 GB without it
    core = model.get_base_model()
    start = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}  # off the card, which is near its share
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=recipe["lr"], weight_decay=0.0)
    ids, end = lambda text: tok(text, add_special_tokens=False).input_ids, closing(tok)
    rows = []
    for q, (_, good, bad, done) in zip(prompts(tok, [p[0] for p in pairs]), pairs):
        q, good, bad = ids(q), ids(good), ids(bad)
        if done is None:  # a single step: what came before it is part of the question, and only the step itself is learnt
            n = len(os.path.commonprefix([good, bad]))
            rows.append((q + good[:n], good[n:], bad[n:]))
        else:
            rows.append((q, good + [end], bad + [end] * done))
    rows = [x for x in rows if x[1] and x[2] and len(x[0]) + max(len(x[1]), len(x[2])) <= 900]  # longer ones would not fit in VRAM's share

    def score(q, *answers):
        """How likely the model finds each answer to q: the sum of the log chances of its words."""
        n = max(map(len, answers))
        x = torch.tensor([q + a + [tok.pad_token_id] * (n - len(a)) for a in answers]).cuda()
        mask = torch.tensor([[1] * (len(q) + len(a)) + [0] * (n - len(a)) for a in answers]).cuda()
        rest()
        with torch.autocast("cuda", torch.bfloat16):
            h = core.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state[:, len(q) - 1:-1]
            here = mask[:, len(q):].bool()  # word scores only where the answers are: they are 100,000 wide
            words = -torch.nn.functional.cross_entropy(
                core.lm_head(h[here]).float() / getattr(core.config, "logits_scaling", 1), x[:, len(q):][here], reduction="none")
        return [w.sum() for w in words.split([len(a) for a in answers])]

    at = LIVE.get("round", seed)
    named = {"round": at, "recipe": recipe, "champion": os.path.basename(addon), "pairs": [
        {"puzzle": p, "question": puzzle(p)[1]["question"], "better": good, "worse": bad, "finished": done}
        for p, good, bad, done in random.Random(seed).sample(pairs, min(12, len(pairs)))]}
    before, t0 = [], time.time()
    with torch.no_grad():
        for row in rows:
            g, b = score(*row)
            before.append(float(g - b))
            if len(before) % 20 == 1:
                live(stage="learning: first look at the pairs", done=len(before), total=len(rows), started=t0, samples=[], **named)
    order, losses, gaps, used, stepped, t0 = list(range(len(rows))), [], [], 0, 0, time.time()
    steps = recipe["epochs"] * -(-len(rows) // 8)
    for _ in range(recipe["epochs"]):
        random.Random(seed).shuffle(order)
        for k, i in enumerate(order):
            q, good, bad = rows[i]
            torch.cuda.empty_cache()  # pairs differ in length, and the scraps they leave would add up past VRAM's share
            g, b = score(q, good, bad)
            loss = push(g, b, before[i], len(good))
            (loss / 8).backward()
            losses.append(loss.item())
            gaps.append(float(g - b))
            used += 2 * len(q) + len(good) + len(bad)
            if k % 8 == 7 or k + 1 == len(order):
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                size, stepped = k % 8 + 1, stepped + 1
                step = {"round": at, "step": stepped, "steps": steps, "loss": round(statistics.mean(losses[-size:]), 4),
                        "prefers": round(sum(x > 0 for x in gaps[-size:]) / size, 3), "grad": round(float(grad), 3),
                        "lr": opt.param_groups[0]["lr"], "tokens": used, "at": time.time()}
                append("steps.jsonl", step)
                live(stage="learning", done=step["step"], total=steps, started=t0, trained=used, samples=[], **named)
                opt.step()
                opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in start:
                p.copy_(torch.lerp(start[n].to(p.device), p, BLEND))
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    average = statistics.mean(losses)
    del opt
    torch.cuda.empty_cache()
    whole = out + ".whole"
    shutil.rmtree(whole, ignore_errors=True)
    model.merge_and_unload().save_pretrained(whole)
    for f in os.listdir(BASE):  # the base's own settings: transformers renames things in them that the converter then misreads
        if f.endswith((".json", ".jinja", ".txt")) and f != "model.safetensors.index.json":
            shutil.copy(os.path.join(BASE, f), whole)
    print(json.dumps({"loss": average, "paused": Rest.paused, "tokens": used}))


# ---------- judging ----------

def exam(brain, tok, pids, stage):
    """One (right, seconds on the mini PC, tokens written) per puzzle."""
    return [(right(p, t), read / READ + wrote / WRITE, wrote)
            for p, (t, read, wrote, _) in zip(pids, answer(brain, tok, pids, stage=stage))]


def per_minute(marks):
    return 60 * sum(m[0] for m in marks) / sum(m[1] for m in marks)


def share(marks):
    return sum(m[0] for m in marks) / len(marks)


def better(old, new, old_guard, new_guard, reps=2000):
    """(accept?, chance it is more accurate, chance it is right more often per minute). Same puzzles for both, resampled in
    pairs. One of the two must have surely improved without the other suffering, and kinds it never practises must hold up."""
    rng, pairs, right_, quick = random.Random(0), list(zip(old + old_guard, new + new_guard)), 0, 0
    for _ in range(reps):
        a, b = zip(*rng.choices(pairs, k=len(pairs)))
        right_ += share(b) > share(a)
        quick += per_minute(b) > per_minute(a)
    right_, quick = right_ / reps, quick / reps
    smarter = right_ >= 0.95 and per_minute(new) >= 0.95 * per_minute(old)
    quicker = quick >= 0.95 and right_ >= 0.7  # "no less right" on points alone let accuracy leak away a little every round
    return (smarter or quicker) and share(new_guard) >= share(old_guard) - 0.02, right_, quick


def check(brain, tok, n):
    """The locked exam: same puzzles every time, never trained on, and never used to accept or reject anything."""
    record(answer(brain, tok, LOCKED, stage="locked exam"), n)


def record(got, n):
    marks = [(right(p, t), read / READ + wrote / WRITE, wrote) for p, (t, read, wrote, _) in zip(LOCKED, got)]
    kinds = {p.split(":")[0] for p in LOCKED}
    rec = {"round": n, "n": len(LOCKED), "right": round(share(marks), 3), "tokens": round(statistics.mean(m[2] for m in marks)),
           "per_min": round(per_minute(marks), 2), "unseen": UNSEEN,
           "by_task": {k: share([m for p, m in zip(LOCKED, marks) if p.startswith(k + ":")]) for k in kinds}}
    append("checks.jsonl", rec)
    texts = {p: {"text": t, "tokens": w, "right": m[0]} for p, (t, _, w, _), m in zip(LOCKED, got, marks)}
    first = os.path.join(RUN, "first-answers.json")
    if not os.path.exists(first):
        save("first-answers.json", texts)
    else:  # the page shows one puzzle both versions got right, where the wording changed most
        with open(first, encoding="utf-8") as f:
            was = json.load(f)
        pick = max(LOCKED, key=lambda p: (was[p]["right"] and texts[p]["right"], abs(was[p]["tokens"] - texts[p]["tokens"])))
        append("samples.jsonl", {"round": n, "question": puzzle(pick)[1]["question"], "before": was[pick], "now": texts[pick]})
    print("locked exam:", json.dumps(rec), flush=True)


# ---------- choosing the recipe ----------

def clamp(recipe):
    out = {}
    for k, (lo, hi) in RANGES.items():
        v = float(recipe.get(k, START[k]))
        v = min(hi, max(lo, v)) if v == v else START[k]
        out[k] = round(v) if isinstance(START[k], int) else v
    return out


def propose(recipe, history):
    """A changed recipe after a plateau, and who suggested it."""
    cmd = os.environ.get("PROPOSER")
    if cmd:
        ask = ("You tune the training of a small language model that learns from pairs of its own answers, right against wrong and short against long. "
               f"Current recipe: {json.dumps(recipe)}. Allowed ranges: {json.dumps(RANGES)}. Recent rounds: "
               f"{json.dumps(history[-12:])}. It has stopped improving. Reply with only a JSON object giving the new recipe.")
        try:
            said = subprocess.run(cmd, shell=True, input=ask, capture_output=True, text=True, encoding="utf-8", timeout=300)
            return clamp({**recipe, **json.loads(re.search(r"\{.*?\}", said.stdout, re.S)[0])}), cmd.split()[0]
        except (subprocess.TimeoutExpired, TypeError, ValueError, AttributeError) as e:
            print("proposer gave nothing usable:", type(e).__name__)  # no retry: random takes this turn
    k = random.choice(list(RANGES))
    return clamp({**recipe, k: recipe[k] * random.choice((0.4, 0.6, 1.6, 2.5))}), "random"


# ---------- the loop ----------

def seeds(n):
    """(exam seed, training seed) for round n. reasoning-gym builds puzzle i from seed + i, so seeds must sit further apart
    than the 1,000 of each kind a round can use, or rounds share puzzles."""
    return 1_000_000 + 20_000 * n, 1_010_000 + 20_000 * n


def fresh(n, seed, levels, avoid, kinds=PRACTICE):
    """n new puzzles spread over the kinds, no question twice."""
    out, seen, i = [], set(avoid), 0
    while len(out) < n and i < 1000:
        for t in kinds:
            pid = f"{t}:{seed}:{i}" + (f":{levels[t]}" if i % 2 and t in levels else "")  # half at its own level, half at the standard difficulty
            try:
                q = puzzle(pid)[1]["question"]
            except ValueError:  # reasoning-gym sometimes fails to build a hard Countdown puzzle
                continue
            if q not in seen and len(out) < n and len(q) < 1000:  # longer ones would not fit the engine's memory
                seen.add(q)
                out.append(pid)
        i += 1
    return out


def save(name, value):
    tmp = os.path.join(RUN, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, os.path.join(RUN, name))


def append(name, rec):
    with open(os.path.join(RUN, name), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def main(rounds):
    os.makedirs(RUN, exist_ok=True)
    host = link.mini()
    if host:
        link.take(host)  # carry on from what the mini PC learnt while this one was off
    if os.name == "nt":  # no idle sleep while this runs; the screen may still turn off, and nothing changes in Settings
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    state_file, log = os.path.join(RUN, "state.json"), os.path.join(RUN, "log.jsonl")
    state = {"round": 0, "champion": "base", "wins": 0, "misses": 0, "recipe": START, "by": "start", "levels": dict.fromkeys(PRACTICE, 0), "trained": []}
    if os.path.exists(state_file):
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
        state["levels"] = {**dict.fromkeys(PRACTICE, 0), **state["levels"]}  # kinds added since it was saved
    history = []
    if os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            history = [json.loads(l) for l in f][-12:]
    raced = [puzzle(p["id"])[1]["question"] for p in make(50, 1)]  # the race and the locked exam are never trained on
    tok = tokenizer()
    path = lambda name: os.path.join(RUN, name)  # a version is an add-on folder plus the .gguf made from it; "base" has no folder
    if not os.path.exists(path("base.gguf")):
        small_file(BASE, path("base.gguf"))
    brain = Brain(path(state["champion"] + ".gguf"))
    if not os.path.exists(os.path.join(RUN, "checks.jsonl")):
        check(brain, tok, 0)
        report.write(RUN)
    while rounds is None or rounds > 0:
        if os.path.exists(os.path.join(HERE, "STOP")):
            print("STOP file found, stopping")
            break
        n, r, t0, Rest.paused = state["round"] + 1, state["recipe"], time.time(), 0
        print(f"round {n}: digging", flush=True)
        USED.update(read=0, wrote=0)
        live(stage="making puzzles", round=n, recipe=r, champion=state["champion"], base=NAME, by=state["by"], misses=state["misses"],
             total=0, samples=[], pairs=[], trained=0, round_started=t0, levels=state["levels"])
        test = fresh(EXAM, seeds(n)[0], state["levels"], state["trained"] + raced)
        guard = fresh(HOLD, seeds(n)[0], {}, raced, GUARD)
        asked = [puzzle(p)[1]["question"] for p in test]
        dig = fresh(r["puzzles"], seeds(n)[1], state["levels"], raced + asked)
        tries = [p for p in dig for _ in range(r["tries"])]
        got = answer(brain, tok, tries, r["temperature"], seed=n, stage="practising")
        false, checked = flawed(tries, got)
        best, fixed = choose(tries, got, false), lessons(brain, tok, tries, got, false)
        best = fixed + [b for b in best if b[0] not in {f[0] for f in fixed}]
        solved = {p for p, *_ in best} | {p for p, (t, _, _, done) in zip(tries, got) if done and right(p, t)}
        old = exam(brain, tok, test + guard, "exam: current champion")
        old, old_guard = old[:len(test)], old[len(test):]
        rec = {"round": n, "recipe": r, "by": state["by"], "levels": dict(state["levels"]), "solved": len(solved), "pairs": len(best), "corrected": len(fixed), "steps_checked": checked, "false_steps": len(false), "dug": len(dig),
               "right": round(share(old), 3), "tokens": round(statistics.mean(m[2] for m in old)), "per_min": round(per_minute(old), 2)}
        won = False
        if len(best) >= 20:
            print(f"round {n}: learning from {len(best)} pairs", flush=True)
            brain.close()  # one model on the card at a time
            loss, trained = learn(best, r, n, path(state["champion"]), path(f"round-{n}"))
            brain = Brain(path(f"round-{n}.gguf"))
            new = exam(brain, tok, test + guard, "exam: new version")
            new, new_guard = new[:len(test)], new[len(test):]
            won, chance_right, chance = better(old, new, old_guard, new_guard)
            rec |= {"loss": round(loss, 3), "trained": trained, "new_right": round(share(new), 3), "new_tokens": round(statistics.mean(m[2] for m in new)),
                    "new_per_min": round(per_minute(new), 2), "chance": round(chance, 3), "chance_right": round(chance_right, 3),
                    "guard": round(share(old_guard), 3), "new_guard": round(share(new_guard), 3)}
        rec["won"] = won
        if won:
            loser, state["champion"] = state["champion"], f"round-{n}"
            state["trained"] = (state["trained"] + [puzzle(p)[1]["question"] for p in {p for p, *_ in best}])[-20000:]
            state["wins"], state["misses"], state["round"] = state["wins"] + 1, 0, n
            state["learner"] = state["check"] = None  # what the mini PC was growing came from the old champion
            save("state.json", state)  # this line is the swap: a crash before or after it leaves a whole champion
            if host:
                link.give(host)
            check(brain, tok, n)
        else:
            state["misses"] += 1
            loser = f"round-{n}"
            if len(best) >= 20:
                brain.close()
                brain = Brain(path(state["champion"] + ".gguf"))
        if loser != "base":
            if not won:  # past champions' add-ons are kept (0.15 GB each), so an earlier one can be brought back
                shutil.rmtree(path(loser), ignore_errors=True)
            if os.path.exists(path(loser + ".gguf")):
                os.remove(path(loser + ".gguf"))
        for t in PRACTICE:  # harder once a type is mostly solved, easier if it is hopeless
            own = [m for p, m in zip(test, new if won else old) if p.startswith(t + ":") and p.count(":") == 3]
            s = share(own) if own else 0  # none short enough at this level: go easier
            state["levels"][t] = min(3, max(0, state["levels"][t] + (s > 0.7) - (s < 0.05)))
        if state["misses"] and state["misses"] % 3 == 0:
            state["recipe"], state["by"] = propose(r, history + [rec])
        state["round"] = n
        rec |= {"minutes": round((time.time() - t0) / 60, 1), "paused_min": round(Rest.paused / 60, 1), "at": int(time.time()), **USED}
        history = (history + [rec])[-12:]
        append("log.jsonl", rec)
        save("state.json", state)
        report.write(RUN)
        if host:
            link.give(host)
        print(json.dumps(rec), flush=True)
        rounds = None if rounds is None else rounds - 1
    brain.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--learn", help=argparse.SUPPRESS)  # used by learn()
    args = ap.parse_args()
    if args.learn:
        LIVE.update(link.loads(link.read(os.path.join(RUN, "live.json"))))  # what the main process was showing
        with open(args.learn, encoding="utf-8") as f:
            train(**json.load(f))
    else:
        main(args.rounds)
