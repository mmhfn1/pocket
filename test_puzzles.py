"""Run: .venv/Scripts/python test_puzzles.py"""
import os
from puzzles import TASKS, dataset, final_answer, make, puzzle, right, table

assert final_answer("2+2\n**Answer:** 4.") == "4" and final_answer("so $\\boxed{7}$") == "7" and final_answer(None) == ""
assert final_answer("Answer: 3\nwait, no\nAnswer: 5") == "5"
ps = make(3, 1)
assert ps == make(3, 1) and len({p["question"] for p in ps}) > 25  # repeatable, and varied
for p in ps:
    true = puzzle(p["id"])[1]["answer"]
    for style in ("Some steps.\nAnswer: {}", "**Answer:** {}", "**Answer: {}**", "Answer: ${}$"):
        assert right(p["id"], style.format(true)), (p["id"], true, final_answer(style.format(true)))
    assert not right(p["id"], "Answer: banana") and not right(p["id"], ""), p["id"]
r = dict(model="m", mode="think", id=ps[0]["id"], text="Answer: banana", ms=2000, gen_n=5, cut=False, mem_mb=1, shared=False, err=None)
good = r | {"text": "Answer: " + dataset(*("countdown", 1))[0]["answer"]}
assert table([r, good])[0]["right/min"] == 15  # half right at 2 s each
for task in TASKS:  # harder levels are marked the same way
    pid = f"{task}:7:0:2"
    assert right(pid, "Answer: " + str(puzzle(pid)[1]["answer"])), pid
assert right("simple_equations:1:0", "Answer: e = 13") and not right("simple_equations:1:0", "Answer: 12 or 13")
for evil in ("__import__('os').mkdir('pwned')", "9**9**9"):  # the library would run these
    assert not right("countdown:1:0", "Answer: " + evil)
assert not os.path.exists("pwned")

from puzzles import EXACT, slips
for task in EXACT:  # marked by comparing text: the true answer passes, another puzzle's does not
    a, b = puzzle(f"{task}:3:0")[1]["answer"], next(x for i in range(1, 50) if (x := puzzle(f"{task}:3:{i}")[1]["answer"]) != puzzle(f"{task}:3:0")[1]["answer"])
    assert right(f"{task}:3:0", f"so\nAnswer: {a}") and not right(f"{task}:3:0", f"so\nAnswer: {b}") and not right(f"{task}:3:0", ""), task
assert slips("98 * 13 = 1274, then 1274 - 56 = 1218.") == (2, 0) and slips("7 × 8 = 54") == (1, 1)
assert slips("(2 + 3) * 4 = 20 and 10 / 3 = 3.33 and 1,000 + 5 = 1,005") == (3, 0)
assert slips("x = 13, 3x + 5 = 20, 2 ** 9 = 7, 29 / 7 = 4 remainder 1, 5 + 6 * 2 = 12 + 5, 1/0 = 3") == (0, 0)  # not plain sums: ignored

print("ok")
