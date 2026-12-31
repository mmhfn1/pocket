"""Run: python test_guard.py (Windows)"""
import os, subprocess, sys, tempfile, time
import psutil
import guard

w = guard.Watch()
ok = dict(cpu=50, watts=40, gpu=60, spare=100)
step = lambda t, **k: w.step(t, **{**ok, **k})
assert step(0) is None and step(1, cpu=92) is None
assert "93 C" in step(2, cpu=93)
assert step(20, cpu=50) and step(40, cpu=71)       # cool but too soon, then long enough but too warm
assert step(41, cpu=70) is None
assert step(50, cpu=95) and step(100) and step(111) is None   # again within ten minutes: a minute's rest
assert step(2000, cpu=95) and step(2031) is None   # long after: half a minute again
w = guard.Watch()
assert [bool(step(t, cpu=None, watts=140)) for t in range(3)] == [False, False, True]  # one short burst is allowed
assert "neither" in guard.Watch().step(0, None, None, 60, 100)
assert guard.Watch().step(0, 50, 40, None, 100) and guard.Watch().step(0, 50, 40, 83, 100) and guard.Watch().step(0, 50, 40, 60, 14)

w = guard.Watch()  # the efficient cores from 85 C until it is down to 70, and while it cannot be measured
assert [w.cores(c) is guard.FAST for c in (50, 84, 85, 71, 70, None, 60)] == [True, True, False, False, True, False, True]

with tempfile.TemporaryDirectory() as d:  # LibreHardwareMonitor's file: a fresh line, a half-written one, an old one
    guard.LOGS, now = os.path.join(d, "*.csv"), time.time()
    def write(at, end=""):
        with open(os.path.join(d, "a.csv"), "w") as f:
            f.write(',/lpc/x/temperature/0,/intelcpu/0/temperature/22\nTime,"CPU Package","CPU Package"\n' + time.strftime("%m/%d/%Y %H:%M:%S", time.localtime(at)) + ",20,71.5\n" + end)
    write(now, "12/29/20")
    assert guard.cpu_temp(now) == 71.5
    write(now - 60)
    assert guard.cpu_temp(now) is None
    write(now)
    open(p := os.path.join(d, "b.csv"), "w").close()  # an older file beside it, and no asking for dates file by file: there can be 17,000
    os.utime(p, (now - 900, now - 900))
    ask, os.path.getmtime = os.path.getmtime, None
    assert guard.cpu_temp(now) == 71.5
    os.path.getmtime = ask
    os.remove(p)
    os.remove(os.path.join(d, "a.csv"))
    assert guard.cpu_temp(now) is None

    # A program started by a program is frozen with it, and both carry on where they were
    path = os.path.join(d, "n")
    count = f"import time\nn=0\nwhile 1:\n n+=1; open({path!r},'w').write(str(n)); time.sleep(.02)"
    child = subprocess.Popen([sys.executable, "-c", f"import subprocess,sys; subprocess.run([sys.executable,'-c',{count!r}])"])
    size = lambda: int(open(path).read() or 0)
    try:
        time.sleep(2)
        guard.move(psutil.Process(), [16, 17])
        assert all(p.cpu_affinity() == [16, 17] for p in psutil.Process().children(recursive=True))
        held = []
        guard.freeze(psutil.Process(), held)
        time.sleep(.2)
        a = size()
        time.sleep(1)
        assert len(held) >= 2 and size() == a > 0
        guard.thaw(held)
        time.sleep(1)
        assert size() > a and child.poll() is None
    finally:
        for p in psutil.Process().children(recursive=True):
            p.kill()
        child.wait()
        time.sleep(.3)
p = guard.Power()
time.sleep(1)
assert 1 < p() < 400
assert len(guard.card()) == 5 and guard.card()[0] > 10
s = guard.Stats()
assert s() == {}
for at, cpu, why in ((0, 50, None), (10, 60, "hot"), (19, None, "hot"), (20, 70, None), (41, 70, "hot")):
    s.add(at, why, cpu=cpu, gpu=60, cpu_watts=None, gpu_watts=1, cpu_busy=1, gpu_busy=1, memory=1)
got = s()["pc"]
assert got["hour"] == [[0, 55, 60, None, 1, 1, 1, 1], [20, 70, 60, None, 1, 1, 1, 1]] and got["pauses"] == 2 and got["cpu"] == 70, got
print("ok")
