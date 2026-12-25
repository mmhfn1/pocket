"""How the PC and the mini PC share one model. Only one of them trains at a time, always from the newest version:

- While the PC trains it sends a line of live numbers every 2 seconds. The mini PC waits while those arrive, and the dashboard,
  which lives on the mini PC, shows them. When the PC is switched off they stop, and within a minute the mini PC carries on.
- When the PC starts it fetches whatever the mini PC made meanwhile. After each round it hands its own newest version back.

The PC finds the mini PC through run/mini.txt, which holds its ssh name (user@address). Without that file each trains alone.
"""
import json, os, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.environ.get("BASE_MODEL", "granite")
RUN, FEED = os.path.join(HERE, "run", os.environ.get("RUN_NAME", NAME)), os.path.join(HERE, "run", "pc.json")
THEIRS = "pocket-evolution"  # the project's folder there, and its run folder in it
SHARED = ("log.jsonl", "checks.jsonl", "samples.jsonl", "steps.jsonl", "first-answers.json")
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]


def read(path):
    """'' if it isn't there, or Windows has it locked for a moment."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def rows(path):
    out = []
    for line in read(path).splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:  # a line still being written
            pass
    return out


def loads(text):
    try:
        return json.loads(text or "{}")
    except ValueError:
        return {}


def mini():
    return read(os.path.join(HERE, "run", "mini.txt")).strip()


# ---------- on the mini PC ----------

def fed():
    """The PC's newest live numbers, or None if it has said nothing for 45 seconds."""
    try:
        if time.time() - os.path.getmtime(FEED) < 45:  # by this machine's own clock, so the two need not agree
            return loads(read(FEED)) or None
    except OSError:
        pass
    return None


def pc_training():
    """Whether the PC is teaching the model this machine also teaches. The study's models are its own, so nothing waits for those."""
    return bool((fed() or {"own": False}).get("own", True))


def receive():
    for line in sys.stdin:
        with open(FEED + ".tmp", "w", encoding="utf-8") as f:
            f.write(line)
        os.replace(FEED + ".tmp", FEED)


# ---------- on the PC ----------

def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return dict(zip(("temp", "watts", "used", "total", "busy"), map(float, out.split(","))))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def more():
    """study.py puts its results here."""
    return {}


def now(card=True):
    steps = rows(os.path.join(RUN, "steps.jsonl"))
    return {**more(), "live": loads(read(os.path.join(RUN, "live.json"))), "machine": gpu() if card else {}, "steps": [s for s in steps if s["round"] == steps[-1]["round"]] if steps else []}


def feed(host):
    """Never raises: losing the mini PC must not stop the training."""
    while True:
        try:
            pipe = subprocess.Popen(["ssh", "-p", "8022", *SSH, host, f"cd {THEIRS} && exec python link.py receive"], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
            while pipe.poll() is None:
                pipe.stdin.write(json.dumps(now()) + "\n")
                pipe.stdin.flush()
                time.sleep(2)
        except (OSError, ValueError) as e:
            print("the mini PC stopped listening:", type(e).__name__, flush=True)
        time.sleep(20)


def copy(*what):
    subprocess.run(["scp", "-q", "-r", "-P", "8022", *SSH, *what], check=True, timeout=1800)


def remote(host, command):
    return subprocess.run(["ssh", "-p", "8022", *SSH, host, command], capture_output=True, text=True, encoding="utf-8", check=True, timeout=60).stdout


def newer(theirs, ours):
    # shortcut: if both trained while out of touch, the one with more rounds behind it wins and the other's are lost; fine while losing touch is rare
    return bool(theirs) and theirs["round"] > ours.get("round", 0)


def take(host):
    """Tells the mini PC to wait, then fetches its version if that is newer. Does nothing if it can't be reached."""
    there = f"{THEIRS}/run/{NAME}"
    try:
        remote(host, "true")
        threading.Thread(target=feed, args=(host,), daemon=True).start()
        for _ in range(30):  # it stops at the end of the answer it is writing
            if loads(remote(host, f"cat {there}/live.json 2>/dev/null || true")).get("stage", "waiting").startswith("waiting"):
                break
            time.sleep(10)
        theirs, ours = loads(remote(host, f"cat {there}/state.json 2>/dev/null || true")), loads(read(os.path.join(RUN, "state.json")))
        if not newer(theirs, ours):
            return
        name = theirs["champion"]
        if name != ours.get("champion"):
            print(f"the mini PC has a newer champion, fetching {name}", flush=True)
            shutil.rmtree(os.path.join(RUN, name), ignore_errors=True)
            copy(f"{host}:{there}/{name}", RUN)
            copy(f"{host}:{there}/{name}.gguf", RUN)
        for f in SHARED:
            copy(f"{host}:{there}/{f}", RUN)
        copy(f"{host}:{there}/state.json", os.path.join(RUN, "state.json"))  # last, so a break above leaves the old version whole
    except (OSError, subprocess.SubprocessError) as e:
        print("could not reach the mini PC, training from this PC's own version:", type(e).__name__, flush=True)


def give(host):
    """Hands this PC's newest version and records to the mini PC."""
    there, state = f"{THEIRS}/run/{NAME}", loads(read(os.path.join(RUN, "state.json")))
    try:
        name = state["champion"]
        if name != "base" and "yes" not in remote(host, f"test -f {there}/{name}.gguf && test -d {there}/{name} && echo yes || true"):
            copy(os.path.join(RUN, name), f"{host}:{there}/")
            copy(os.path.join(RUN, name + ".gguf"), f"{host}:{there}/{name}.gguf.part")
            remote(host, f"mv {there}/{name}.gguf.part {there}/{name}.gguf")
        copy(*(p for f in SHARED if os.path.exists(p := os.path.join(RUN, f))), f"{host}:{there}/")
        copy(os.path.join(RUN, "state.json"), f"{host}:{there}/state.json.part")
        remote(host, f"mv {there}/state.json.part {there}/state.json")  # the swap, once everything it names is there
    except (OSError, subprocess.SubprocessError) as e:
        print("could not hand over to the mini PC, trying again after the next round:", type(e).__name__, flush=True)


if __name__ == "__main__":
    {"receive": receive, "give": lambda: give(mini())}[sys.argv[1]]()
