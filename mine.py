"""The non-stop trainer. Each round: dig up fresh puzzles, try each several times, learn from the shortest right
answer, then sit a fresh exam. The new version replaces the old one only if it is measurably better.

    .venv/Scripts/python mine.py                run until stopped (Ctrl+C, or create a file called STOP)
    .venv/Scripts/python mine.py --rounds 1     run a set number of rounds

Everything is saved after each round, so it can be stopped and started at any time. The model learns only from its own
answers, marked by code. When it stops improving, the training recipe changes: at random, or by asking whatever command
PROPOSER names (e.g. PROPOSER="claude -p" now, "ollama run qwen3.5" later). A proposer only ever sets numbers in RANGES.
"""
import argparse, ctypes, json, os, random, re, shutil, statistics, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ["USE_HUB_KERNELS"], os.environ["HF_HUB_OFFLINE"] = "0", "1"  # never fetch models or add-on code mid-run
from transformers import AutoTokenizer

import report
from bench import MODES
from puzzles import TASKS, make, puzzle, right

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.environ.get("BASE_MODEL", "granite")  # a folder in models/; each base keeps its own history in run/
BASE, RUN = os.path.join(HERE, "models", NAME), os.path.join(HERE, "run", NAME)
RULE, LIMIT = MODES["think"]
READ, WRITE = 38.0, 15.0  # tokens a second on the mini PC (Qwen3.5 0.8B, first trial); turns token counts into its time
RANGES = {"lr": (1e-5, 1e-3), "tries": (2, 16), "temperature": (0.3, 1.2), "epochs": (1, 3), "puzzles": (100, 1200)}
START = {"lr": 1e-4, "tries": 8, "temperature": 0.8, "epochs": 1, "puzzles": 400}
WARM = 70  # degrees where naps begin; they grow with the heat, so the card settles in the mid to high 70s. Its own limit is 83
VRAM = 0.21  # share of the card training may use: Windows also counts this against the PC's own 28 GB, so more starves other apps
EXAM, AT_ONCE, PORT = 500, 48, 8098
TOOLS = os.path.join(HERE, "tools")
UNSEEN = ("coin_flip", "gcd", "base_conversion", "letter_counting")  # kinds it never trains on: is it smarter, or just drilled?
LOCKED = [p["id"] for p in make(20, 1)] + [f"{t}:1:{i}" for t in UNSEEN for i in range(20)]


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

    def ask(self, ids, temperature, seed):
        gate()
        body = {"prompt": ids, "n_predict": LIMIT, "temperature": temperature, "seed": seed,
                "samplers": ["top_k", "top_p", "temperature"], "top_k": 64 if temperature else 1, "top_p": 0.95,  # no top_k = 6x slower
                "cache_prompt": False}
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        return out["content"], len(ids), out["tokens_predicted"], out["stop_type"] == "eos"

    def close(self):
        self.proc.kill()
        self.proc.wait(30)


def prompts(tok, pids):
    return [tok.apply_chat_template([{"role": "user", "content": f"{puzzle(p)[1]['question']}\n\n{RULE}"}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for p in pids]


def answer(brain, tok, pids, temperature=0, seed=0):
    """[(text, tokens read, tokens written, finished)] in the order given."""
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts(tok, pids)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        got = list(pool.map(lambda k: brain.ask(ids[k], temperature, seed * 100_003 + k), range(len(ids))))
    if sum("!!!!!!!!" in g[0] for g in got) > len(got) / 50:
        raise RuntimeError("the engine is writing garbage, so its scores mean nothing")  # stop rather than learn from it
    return got


def small_file(folder, out):
    """Turns a trainable model folder into the compressed file llama.cpp runs, here and on the mini PC."""
    big = out + ".f16"
    env = {**os.environ, "PYTHONPATH": os.path.join(TOOLS, "llama.cpp", "gguf-py")}
    subprocess.run([sys.executable, os.path.join(TOOLS, "llama.cpp", "convert_hf_to_gguf.py"), folder, "--outtype", "f16",
                    "--outfile", big], env=env, check=True, capture_output=True)
    subprocess.run([os.path.join(TOOLS, "cuda", "llama-quantize.exe"), big, out, "Q4_0"], check=True, capture_output=True)
    os.remove(big)


def choose(tries, got):
    """{puzzle: (text, tokens)} to learn from. The shortest right answer is often a lucky guess, so it is used only for
    puzzles solved at least half the time; harder ones teach their middle-length right answer: be right first, then brief."""
    found, count = {}, {}
    for p, (text, _, wrote, done) in zip(tries, got):
        count[p] = count.get(p, 0) + 1
        if done and right(p, text):
            found.setdefault(p, []).append((wrote, text))
    out = {}
    for p, f in found.items():
        f.sort()
        wrote, text = f[0] if len(f) >= count[p] / 2 else f[len(f) // 2]
        out[p] = (text, wrote)
    return out


def learn(pairs, recipe, seed, addon, out):
    """Runs the training below as its own process, so that all its memory is handed back before the engine starts again: this
    PC has only 28 GB for everything. Returns the average loss."""
    job = os.path.join(RUN, "job.json")
    save("job.json", {"pairs": pairs, "recipe": recipe, "seed": seed, "addon": addon, "out": out})
    done = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--learn", job], stdout=subprocess.PIPE,
                          text=True, check=True, env={**os.environ, "BASE_MODEL": NAME})
    said = json.loads(done.stdout.strip().splitlines()[-1])
    Rest.paused += said["paused"]
    small_file(out + ".whole", out + ".gguf")
    shutil.rmtree(out + ".whole")
    return said["loss"]


def train(pairs, recipe, seed, addon, out):
    """Carries on training the add-on (LoRA) in folder addon with (puzzle id, answer) pairs; saves it in out, plus the whole model in out.whole.
    All learning lives in that one add-on at full precision and is merged into a fresh copy of the base each time, so rounding
    never builds up. Retraining every weight instead would need more memory than the PC can spare."""
    import torch  # here, not at the top: the main process never needs it, and it is a big one to keep loaded
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(VRAM)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})  # straight to the card
    if os.path.isdir(addon):
        model = PeftModel.from_pretrained(model, addon, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.train()
    model.gradient_checkpointing_enable({"use_reentrant": False})  # Qwen3.5's word-by-word layers need over 24 GB without it
    core = model.get_base_model()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=recipe["lr"], weight_decay=0.0)
    rows = [(tok(p, add_special_tokens=False).input_ids, tok(a, add_special_tokens=False).input_ids + [tok.eos_token_id])
            for p, a in zip(prompts(tok, [p for p, _ in pairs]), (a for _, a in pairs))]
    rng, losses = random.Random(seed), []
    for _ in range(recipe["epochs"]):
        rng.shuffle(rows)
        for k in range(0, len(rows), 2):
            rest()
            part = rows[k:k + 2]
            n = max(len(p) + len(a) for p, a in part)
            ids = torch.tensor([p + a + [tok.pad_token_id] * (n - len(p) - len(a)) for p, a in part]).cuda()
            want = torch.tensor([[-100] * len(p) + a + [-100] * (n - len(p) - len(a)) for p, a in part]).cuda()
            mask = torch.tensor([[1] * (len(p) + len(a)) + [0] * (n - len(p) - len(a)) for p, a in part]).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                h = core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
                here = want[:, 1:] != -100  # word scores only where the answer is: Qwen's vocabulary is 248,000 wide
                loss = torch.nn.functional.cross_entropy(
                    core.lm_head(h[here]).float() / getattr(core.config, "logits_scaling", 1), want[:, 1:][here])
            (loss / 4).backward()
            losses.append(loss.item())
            if k % 8 == 6 or k + 2 >= len(rows):  # one step per 8 answers, read 2 at a time to save memory
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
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
    print(json.dumps({"loss": average, "paused": Rest.paused}))


# ---------- judging ----------

def exam(brain, tok, pids):
    """One (right, seconds on the mini PC, tokens written) per puzzle."""
    return [(right(p, t), read / READ + wrote / WRITE, wrote)
            for p, (t, read, wrote, _) in zip(pids, answer(brain, tok, pids))]


def per_minute(marks):
    return 60 * sum(m[0] for m in marks) / sum(m[1] for m in marks)


def share(marks):
    return sum(m[0] for m in marks) / len(marks)


def better(old, new, reps=2000):
    """(accept?, chance the new one really is faster at being right). Same puzzles for both, resampled in pairs."""
    rng, pairs, wins = random.Random(0), list(zip(old, new)), 0
    for _ in range(reps):
        s = rng.choices(pairs, k=len(pairs))
        wins += per_minute([b for _, b in s]) > per_minute([a for a, _ in s])
    # shortcut: "no less accurate" is a plain comparison, so a true tie is refused half the time; use a margin if it stalls
    return wins / reps >= 0.95 and share(new) >= share(old), wins / reps


def check(brain, tok, n):
    """The locked exam: same puzzles every time, never trained on, and never used to accept or reject anything."""
    got = answer(brain, tok, LOCKED)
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
        ask = ("You tune the training of a small language model that learns from its own shortest correct answers. "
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

def fresh(n, seed, levels, avoid):
    """n new puzzles spread over the tasks. Training uses odd seeds and exams even ones, and no question repeats."""
    out, seen, i = [], set(avoid), 0
    while len(out) < n and i < 1000:
        for t in TASKS:
            pid = f"{t}:{seed}:{i}:{levels[t]}"
            try:
                q = puzzle(pid)[1]["question"]
            except ValueError:  # reasoning-gym sometimes fails to build a hard Countdown puzzle
                continue
            if q not in seen and len(out) < n:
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
    if os.name == "nt":  # no idle sleep while this runs; the screen may still turn off, and nothing changes in Settings
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    state_file, log = os.path.join(RUN, "state.json"), os.path.join(RUN, "log.jsonl")
    state = {"round": 0, "champion": "base", "wins": 0, "misses": 0, "recipe": START, "by": "start", "levels": dict.fromkeys(TASKS, 0), "trained": []}
    if os.path.exists(state_file):
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
    history = []
    if os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            history = [json.loads(l) for l in f][-12:]
    raced = [puzzle(p["id"])[1]["question"] for p in make(50, 1)]  # the race and the locked exam are never trained on
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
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
        test = fresh(EXAM, 1_000_000 + 2 * n, state["levels"], state["trained"] + raced)
        asked = [puzzle(p)[1]["question"] for p in test]
        dig = fresh(r["puzzles"], 1_000_001 + 2 * n, state["levels"], raced + asked)
        tries = [p for p in dig for _ in range(r["tries"])]
        got = answer(brain, tok, tries, r["temperature"], seed=n)
        best = choose(tries, got)
        old = exam(brain, tok, test)
        rec = {"round": n, "recipe": r, "by": state["by"], "levels": dict(state["levels"]), "solved": len(best), "dug": len(dig),
               "right": round(share(old), 3), "tokens": round(statistics.mean(m[2] for m in old)), "per_min": round(per_minute(old), 2)}
        won = False
        if len(best) >= 20:
            print(f"round {n}: learning from {len(best)} answers", flush=True)
            brain.close()  # one model on the card at a time
            loss = learn([(p, a) for p, (a, _) in best.items()], r, n, path(state["champion"]), path(f"round-{n}"))
            brain = Brain(path(f"round-{n}.gguf"))
            new = exam(brain, tok, test)
            won, chance = better(old, new)
            rec |= {"loss": round(loss, 3), "new_right": round(share(new), 3), "new_tokens": round(statistics.mean(m[2] for m in new)),
                    "new_per_min": round(per_minute(new), 2), "chance": round(chance, 3)}
        rec["won"] = won
        if won:
            loser, state["champion"] = state["champion"], f"round-{n}"
            state["trained"] = (state["trained"] + [puzzle(p)[1]["question"] for p in best])[-20000:]
            state["wins"], state["misses"], state["round"] = state["wins"] + 1, 0, n
            save("state.json", state)  # this line is the swap: a crash before or after it leaves a whole champion
            check(brain, tok, n)
        else:
            state["misses"] += 1
            loser = f"round-{n}"
            if len(best) >= 20:
                brain.close()
                brain = Brain(path(state["champion"] + ".gguf"))
        if loser != "base":
            shutil.rmtree(path(loser), ignore_errors=True)
            if os.path.exists(path(loser + ".gguf")):
                os.remove(path(loser + ".gguf"))
        for t in TASKS:  # harder once a type is mostly solved, easier if it is hopeless
            s = share([m for p, m in zip(test, new if won else old) if p.startswith(t + ":")])
            state["levels"][t] = min(3, max(0, state["levels"][t] + (s > 0.7) - (s < 0.05)))
        if state["misses"] and state["misses"] % 3 == 0:
            state["recipe"], state["by"] = propose(r, history + [rec])
        state["round"] = n
        rec |= {"minutes": round((time.time() - t0) / 60, 1), "paused_min": round(Rest.paused / 60, 1), "at": int(time.time())}
        history = (history + [rec])[-12:]
        append("log.jsonl", rec)
        save("state.json", state)
        report.write(RUN)
        print(json.dumps(rec), flush=True)
        rounds = None if rounds is None else rounds - 1
    brain.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--learn", help=argparse.SUPPRESS)  # used by learn()
    args = ap.parse_args()
    if args.learn:
        with open(args.learn, encoding="utf-8") as f:
            train(**json.load(f))
    else:
        main(args.rounds)
