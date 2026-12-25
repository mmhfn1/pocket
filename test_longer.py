"""Which runs get the longer exam, and that a stray engine is refused, without a model. Run: .venv/Scripts/python test_longer.py"""
import socket
import longer, mine, study

row = lambda m, a, s, n, f: {"model": m, "arm": a, "seed": s, "round": n, "practised": {"finished": f}}
seen = [row("a", "base", 0, 0, .99), row("a", "lean", 1, 3, .80),                # few cut off at the start: never, whatever comes later
        row("b", "base", 0, 0, .81), *(row("b", "lean", 1, n, .99) for n in (1, 2, 3)), row("b", "none", 1, 2, .9)]
assert longer.todo(seen, []) == [("b", "base", 0), ("b", "lean", 1)]             # the start and last rounds only
assert longer.todo(seen, [{"model": "b", "arm": "base", "seed": 0}]) == [("b", "lean", 1)]
assert longer.TOGETHER * (longer.ROOM + 423) <= mine.AT_ONCE * 768               # all the questions fit at their longest

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    s.listen()
    mine.PORT = s.getsockname()[1]
    study.start = lambda gguf: 1 / 0                                             # must not get this far
    try:
        longer.run("base", 0)
        raise SystemExit("an engine that was already there was used")
    except RuntimeError as e:
        assert "study.py" in str(e), e
print("ok")
