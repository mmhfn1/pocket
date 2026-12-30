"""Runs the study and looks after the PC. When the CPU or the graphics card gets too hot, everything the study is running is
frozen where it stands, not ended, and carries on from the same point once it has cooled down.

    .venv/Scripts/python guard.py          the pilot (seed 1)
    .venv/Scripts/python guard.py 1 2 3 4  these seeds

CPU temperature comes from LibreHardwareMonitor, open as administrator with Log Sensors on. Without it the guard goes by CPU
power, which Windows gives to anyone, and is stricter. Every reading goes to run/guard.csv at once, so the last ones survive a
power cut."""
import csv, ctypes, glob, os, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\LibreHardwareMonitor.*\LibreHardwareMonitorLog-*.csv")
HOT, COOL = 93, 70          # CPU, Celsius; it slows itself down at 100
GPU_HOT, GPU_COOL = 83, 65  # the study's own naps begin well below this
WATTS = 130                 # CPU limit while its temperature cannot be read; this PC held 65-72 C at about 100 W
SPARE = 15                  # gigabytes of disk to leave free
THREADS = 0xFFFF            # the 8 fast cores of an i7-14700K; 0xFFF0000, the efficient ones, run 12 C cooler and about 40% slower


class Watch:
    """Decides from the readings whether to hold the work. Each hold lasts at least half a minute, and twice as long as the
    one before if that ended less than ten minutes ago, so that a cooler which cannot keep up gets longer and longer rests."""

    def __init__(self):
        self.why, self.since, self.ended, self.rest, self.over = None, 0, -1e9, 30, 0

    def step(self, now, cpu, watts, gpu, spare):
        self.over = self.over + 1 if cpu is None and watts is not None and watts >= WATTS else 0
        bad = (f"CPU at {cpu:.0f} C" if cpu is not None and cpu >= HOT else
               f"CPU at {watts:.0f} W and its temperature cannot be read" if self.over >= 3 else
               "neither CPU temperature nor power can be read" if cpu is None and watts is None else
               "the graphics card cannot be read" if gpu is None else
               f"graphics card at {gpu:.0f} C" if gpu >= GPU_HOT else
               f"only {spare:.0f} GB of disk left" if spare < SPARE else None)
        if bad and not self.why:
            self.rest = min(600, self.rest * 2) if now - self.ended < 600 else 30
            self.why, self.since = bad, now
        elif self.why and not bad and now - self.since >= self.rest and (cpu is None or cpu <= COOL) and gpu <= GPU_COOL:
            self.why, self.ended = None, now
        return self.why


def cpu_temp(now):
    """From the newest line LibreHardwareMonitor has written, or None if that is not fresh."""
    try:
        path = max(glob.glob(LOGS), key=os.path.getmtime)
        with open(path, encoding="utf-8", errors="replace") as f:
            at = next(i for i, (key, name) in enumerate(zip(*(next(csv.reader([f.readline()])) for _ in range(2)))) if key.startswith("/intelcpu/") and "/temperature/" in key and name == "CPU Package")
            f.seek(max(f.tell(), os.path.getsize(path) - 16384))
            row = next(csv.reader([f.read().split("\n")[-2]]))  # what follows the last line break may be half a line
        fresh = abs(now - time.mktime(time.strptime(row[0], "%m/%d/%Y %H:%M:%S"))) < 10
        return float(row[at]) if fresh and float(row[at]) > 0 else None
    except (ValueError, IndexError, StopIteration, OSError):
        return None


class Power:
    """CPU watts since the last look, from Windows' own energy counter."""

    def __init__(self):
        self.pdh, self.query, self.counter = ctypes.windll.pdh, ctypes.c_void_p(), ctypes.c_void_p()
        self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query))
        self.pdh.PdhAddEnglishCounterW(self.query, r"\Energy Meter(RAPL_Package0_PKG)\Power", None, ctypes.byref(self.counter))
        self.pdh.PdhCollectQueryData(self.query)

    def __call__(self):
        class Value(ctypes.Structure):
            _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]
        v = Value()
        self.pdh.PdhCollectQueryData(self.query)
        return v.value / 1000 if self.pdh.PdhGetFormattedCounterValue(self.counter, 0x200, None, ctypes.byref(v)) == 0 and v.value > 0 else None


def card():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        return [float(x) for x in out.split(",")]
    except (OSError, ValueError, subprocess.SubprocessError):
        return [None, None]


def freeze(me, held):
    """Suspends everything this program has started, and what those have started meanwhile. This program itself and its line to the dashboard stay awake."""
    import psutil
    while new := [p for p in me.children(recursive=True) if p not in held and p.name() not in ("nvidia-smi.exe", "ssh.exe")]:
        for p in new:
            held.append(p)
            try:
                p.suspend()
            except psutil.Error:
                pass


def thaw(held):
    import psutil
    while held:
        try:
            held.pop().resume()
        except psutil.Error:
            pass


def guard():
    import psutil
    me, held, watch, power, was = psutil.Process(), [], Watch(), Power(), None
    with open(os.path.join(HERE, "run", "guard.csv"), "a", encoding="utf-8") as log:
        while True:
            time.sleep(1)
            try:
                now, (gpu, gpu_watts) = time.time(), card()
                cpu, watts = cpu_temp(now), power()
                why = watch.step(now, cpu, watts, gpu if gpu_watts is not None else None, shutil.disk_usage(HERE).free / 1e9)
                log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{cpu},{watts and round(watts)},{gpu},{gpu_watts},{why or ''}\n")
                log.flush()
                os.fsync(log.fileno())
                if why:
                    freeze(me, held)
                elif held:
                    thaw(held)
                if why != was:
                    print(time.strftime("%H:%M:%S"), f"paused: {why}" if why else "carrying on", flush=True)
                    was = why
            except (psutil.Error, OSError) as e:
                print("guard:", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    import study
    k, me = ctypes.windll.kernel32, ctypes.c_void_p(-1)
    k.SetPriorityClass(me, 0x4000)  # below normal: other programs go first
    if not k.SetProcessAffinityMask(me, ctypes.c_size_t(THREADS)):  # what it starts gets the same limit
        sys.exit("the CPU limit could not be set")
    study.SEEDS = tuple(map(int, sys.argv[1:])) or (1,)
    threading.Thread(target=guard, daemon=True).start()
    study.main(None)
