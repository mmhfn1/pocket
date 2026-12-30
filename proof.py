"""Checks the model's working step by step, with proofs. claims() finds the steps in an answer that say something exact (sums,
divisions with remainders, algebra, dates, common divisors, comparisons, primes, bits, clock times) and writes each as a Lean proposition. prove() has Lean's kernel
prove each one, or prove its opposite. The model writes ordinary words; it never has to know Lean.

The model's own text never reaches Lean, which can run programs: only numbers and symbols rebuilt here do.
"""
import ast, datetime, functools, hashlib, json, os, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = os.path.join(HERE, "tools", "lean", "bin", "lean.exe" if os.name == "nt" else "lean")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
HEAD = """def weekday (y m d : Nat) : Nat :=  -- 0 is Monday; days counted from 1 March of year 0
  let a := if m ≤ 2 then y - 1 else y
  let k := (m + 9) % 12
  (365 * a + a / 4 - a / 100 + a / 400 + (153 * k + 2) / 5 + d + 1) % 7
def isPrime (n : Nat) : Bool := 2 ≤ n && (List.range 100).all fun k => k < 2 || n ≤ k || n % k != 0  -- for n below 10000
"""

NUMBER = r"(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?|\.\d+)"
TOKEN = re.compile(rf"\s*(?:(?P<num>{NUMBER})(?P<pct>\s*%)?(?![\d.]*\d)|(?P<op>\*\*|[-+*/^()=≈])|(?P<word>[A-Za-z][A-Za-z'’\-]*)|(?P<other>\S))")


def tidy(text):
    text = re.sub(r"\\(?:d|t)?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\times|\\cdot|[×·⋅]", "*", re.sub(r"\\div|÷", "/", text)).replace("−", "-").replace("–", "-").replace("\\approx", "≈")
    text = re.sub(r"\\text\{([^{}]*)\}", r" \1 ", re.sub(r"\\[\[\]()]|\\,|[$°`]|\*\*(?=[A-Z])|(?<=[:a-z])\*\*", " ", text))
    text = re.sub(r"(?<=[\w)])\s+x\s+(?=[\d(])", " * ", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))
    return re.sub(r"\^\{(\d+)\}", r"^\1", text)


class Bad(ValueError):
    pass


def tree(text):
    try:
        return ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise Bad


def value(n, x=None):
    """The exact value of a parsed sum, with the unknown (if any) taken as x."""
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return Fraction(ast.unparse(n)) if type(n.value) is float else Fraction(n.value)
    if isinstance(n, ast.Name) and x is not None:
        return x
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        return -value(n.operand, x) if isinstance(n.op, ast.USub) else value(n.operand, x)
    if isinstance(n, ast.BinOp):
        a, b = value(n.left, x), value(n.right, x)
        if isinstance(n.op, ast.Pow):
            if b.denominator != 1 or not 0 <= b <= 64 or abs(a) > 10**6:
                raise Bad
            return a ** int(b)
        if isinstance(n.op, ast.Div) and b == 0:
            raise Bad
        for kind, f in ((ast.Add, lambda: a + b), (ast.Sub, lambda: a - b), (ast.Mult, lambda: a * b), (ast.Div, lambda: a / b)):
            if isinstance(n.op, kind):
                return f()
    raise Bad


def lean(n):
    """The same sum as Lean text, built only from the parsed tree."""
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        v = Fraction(ast.unparse(n)) if type(n.value) is float else Fraction(n.value)
        return str(v.numerator) if v.denominator == 1 else f"({v.numerator} / {v.denominator})"
    if isinstance(n, ast.Name):
        return "v"
    if isinstance(n, ast.UnaryOp):
        return f"(-{lean(n.operand)})" if isinstance(n.op, ast.USub) else lean(n.operand)
    if isinstance(n, ast.BinOp):
        if isinstance(n.op, ast.Pow):
            return f"({lean(n.left)} ^ ({int(value(n.right))} : Nat))"
        return f"({lean(n.left)} {({ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'})[type(n.op)]} {lean(n.right)})"
    raise Bad


def equation(left, right, close=None):
    """(proposition, is it true?) for one stated equality, or None when it is too loose to judge."""
    a, b = value(left), value(right)
    if max(map(abs, (a.numerator, a.denominator, b.numerator, b.denominator))) > 10**40:
        return None
    if a != b and close is not None:  # a rounded result: right to the places shown
        return f"({lean(left)} - {lean(right)} : Rat) < 1 / {10**close} ∧ ({lean(right)} - {lean(left)} : Rat) < 1 / {10**close}", abs(a - b) < Fraction(1, 10**close)
    return f"({lean(left)} : Rat) = {lean(right)}", a == b


def sums(line):
    """Equalities between plain sums in one line, reading past units such as '22 crabs * 10 legs = 220 legs'."""
    line = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)*", "", line)
    parts, now, words, chains = [], [], 0, []  # parts: finished sides of the current chain; now: the side being read
    part, named = False, False  # part: this side began inside something unread, such as '73e - 85'; named: a word came just before it

    def end():
        nonlocal parts, now, words, part, named
        if parts and now and not part:
            chains.append(parts + [now])
        elif len(parts) > 1:
            chains.append(parts)
        parts, now, words, part, named = [], [], 0, False, False

    for m in TOKEN.finditer(line):
        last = now[-1] if now else None
        if m["num"]:
            if last is not None and last not in "+-*/^(" and last != "**":  # '4 hours 25 minutes': not one number
                now = []
                end()
            now += [f"({int(m['num'], 16)}+0)" if m["num"][:2].lower() == "0x" else m["num"]] + (["/100"] if m["pct"] else [])
            words = 0
        elif m["op"] in ("=", "≈"):
            if not now or now[-1] in "+-*/^(" or part or (named and not parts and len(now) == 1):
                end()
            else:
                parts.append(now + (["~"] if m["op"] == "≈" else []))
                now, words = [], 0
        elif m["op"]:
            op = "**" if m["op"] == "^" else m["op"]
            if op == "(" and last is not None and last not in ("+", "-", "*", "/", "("):
                end()  # words in brackets after a number, usually
            if last is None and op not in ("(", "-", "+"):
                end()
                part = op != ")"
                continue
            now.append(op)
        elif m["word"] and len(m["word"]) > 2 and last is not None and last not in ("+", "-", "*", "/", "(", "**") and words < 3 and m["word"].lower() not in (
                "and", "then", "the", "from", "into", "with", "remainder", "minus", "plus", "times", "divided", "equals", "for", "but"):
            words += 1  # a unit
        else:
            half = bool(m["word"] and len(m["word"]) == 1 or m["other"] and m["other"] in "[{<>!_|&")
            if half:
                now = []  # '2520 / 252 = 252o / 252': that last side was only half read
            end()
            part, named = half, bool(m["word"])
    end()
    for chain in chains:
        sides = []
        for s in chain:
            loose = s[-1] == "~"
            text = "".join(s[:-1] if loose else s)
            while text.count(")") > text.count("(") and text.endswith(")"):
                text = text[:-1]
            while text.count("(") > text.count(")") and text.startswith("("):
                text = text[1:]
            sides.append((re.sub(r"(?<![\d.])0+(?=\d)", "", text), loose))
        for (a, loose), (b, _) in zip(sides, sides[1:]):
            if not re.search(r"\d.*[-+*/]", a):  # '12 = 5 + 7' says as much as '5 + 7 = 12'
                a, b = b, a
            if not re.search(r"\d.*[-+*/]", a) or len(a) > 200 or len(b) > 200:
                continue
            try:
                left, right = tree(a), tree(b)
                x, y = value(left), value(right)
                if a.endswith("+0)") and re.fullmatch("[01]{6,}", b):  # written out in binary
                    continue
                if x != y:
                    run = re.match(r"-?[\d.]+(?=[-+*/])", b)  # '20 + 5 = 25 + 3 = 28': each result carried straight on
                    if run and value(tree(run[0])) == x:
                        b, right, y = run[0], tree(run[0]), x
                    if "%" in line or "/100" in a + b:
                        if y * 100 == x or x * 100 == y:
                            continue
                places = len(b.split(".")[1]) if re.fullmatch(r"-?\d+\.\d+", b) else 0
                if x != y and x.denominator > 1 and not places and re.fullmatch(r"-?\d+", b) and abs(x - y) < 1:
                    continue  # rounded to a whole number without saying so
                got = equation(left, right, places if x != y and (places or loose) and (x.denominator > 1 or loose) else None)
                if got:
                    yield *got, x
            except (Bad, ZeroDivisionError, OverflowError):
                continue


PLAIN = r"(?<![\w.,])-?\d+(?:\.\d+)?(?![\d,]*\d)"
FACTS = {
    "than": re.compile(rf"({PLAIN}) is (?:also )?(?P<said>less|smaller|lower|greater|larger|bigger|higher) than ({PLAIN})(?!\s*[-+*/×÷^%])", re.I),
    "prime": re.compile(r"(?<![\w.,/*+-])(\d{1,4})(?: is |: )(?P<said>(?:a |not a |not )?prime)\b(?! fact)", re.I),
    "divides": re.compile(r"(?<![\w.,/*+-])(\d+) (?P<said>is(?: not)? divisible) by (\d+)\b(?!,? *(?:and|or|,) *\d|\.\d)", re.I),
    "divisors": re.compile(r"(?<![\w.,/*+-])(\d+): Divisible by (?P<said>\d+(?:(?:,? and |, )\d+)*)\b(?!\.\d)", re.I),
    "bits": re.compile(r"(?<![\w.])(0x[0-9a-f]+|\d+) *(>>|<<|&|\|) *(0x[0-9a-f]+|\d+) *= *(?P<said>0x[0-9a-f]+|\d+)\b(?!\s*[-+*/>&<|^.]\s*\w)", re.I),
    "binary": re.compile(r"(?:binary (?:representation|form) of |)(?<![\w.,])(\d+)(?: in binary)? is:? *\**(?P<said>[01]{3,})\b(?![.,]\d)", re.I),
    "clock": re.compile(r"from (\d\d?):(\d\d) to (\d\d?):(\d\d)(?!:)(?: is|:| =) (?P<said>(\d+) hours?(?:,? and |,? )(\d+) minutes?)(?!,? (?:and )?\d)", re.I)}
UNSURE = re.compile(r"\b(?:if|whether|assume|suppose|check|unless|which|not all)\b|\?", re.I)


def facts(line):
    """(match, what it should have said or None, proposition, is it true?) for exact statements that are not equations."""
    if UNSURE.search(line):
        return
    for kind, pattern in FACTS.items():
        for m in pattern.finditer(line):
            said, g = m["said"], m.groups()
            if re.search(r"[\w).].*[-+*/×÷^=]\s*$", re.sub(r"^\s*\d+[.)]\s", "", line[:m.start()])) or max(map(len, g)) > 60:  # the tail end of something longer
                continue
            if kind == "than":
                a, b, less = Fraction(g[0]), Fraction(g[2]), said.lower() in ("less", "smaller", "lower")
                put = lambda x: f"({x.numerator} / {x.denominator} : Rat)"
                yield m, None if a == b else "less" if a < b else "greater", f"{put(a)} < {put(b)}" if less else f"{put(b)} < {put(a)}", a < b if less else a > b
            elif kind == "prime":
                n, no = int(g[0]), "not" in said.lower()
                yes = n > 1 and all(n % k for k in range(2, int(n**0.5) + 1))
                yield m, "prime" if yes else "not prime", f"isPrime {n} = {'false' if no else 'true'}", yes != no
            elif kind == "divides" and int(g[2]):
                no, holds = " not " in said, int(g[0]) % int(g[2]) == 0
                yield m, "is divisible" if holds else "is not divisible", f"({g[0]} : Nat) % {int(g[2])} {'≠' if no else '='} 0", holds != no
            elif kind == "divisors":
                every = [int(x) for x in re.findall(r"\d+", said)]
                if all(every):
                    yield m, None, " ∧ ".join(f"({int(g[0])} : Nat) % {x} = 0" for x in every), all(int(g[0]) % x == 0 for x in every)
            elif kind == "bits":
                a, b, c = (int(x, 16 if x[:2].lower() == "0x" else 10) for x in (g[0], g[2], said))
                if g[1] in (">>", "<<") and b > 64:
                    continue
                true = {">>": lambda: a >> b, "<<": lambda: a << b, "&": lambda: a & b, "|": lambda: a | b}[g[1]]()
                sign = {">>": ">>>", "<<": "<<<", "&": "&&&", "|": "|||"}[g[1]]
                yield m, hex(true) if said[:2].lower() == "0x" else str(true), f"(({a} : Nat) {sign} {b}) = {c}", true == c
            elif kind == "binary" and ("binary" in line[:m.end()].lower()):
                yield m, f"{int(g[0]):b}", f"(0b{said} : Nat) = {int(g[0])}", int(said, 2) == int(g[0])
            elif kind == "clock":
                h, mi, h2, mi2 = map(int, g[:4])
                if max(h, h2) < 24 and max(mi, mi2) < 60:
                    start, end, took = h * 60 + mi, h2 * 60 + mi2, int(g[5]) * 60 + int(g[6])
                    true = (end - start) % 1440
                    yield m, f"{true // 60} hours and {true % 60} minutes", f"(({end} + 1440 - {start}) % 1440 : Nat) = {took}", true == took


def claims(text, question="", wide=True):
    """[(Lean proposition, is it true?)] for every exact step in an answer, in order, each once. Not wide: plain sums only."""
    if not wide:
        return list(dict.fromkeys(c[:2] for line in tidy(text).splitlines() for c in sums(line)))
    found, text = [f[2:] for line in text.splitlines() for f in facts(line)], tidy(text)
    for line in text.splitlines():
        rest = line
        for m in re.finditer(r"(?<![\d.*/+^-])(\d+) */ *(\d+) *(?:=|is|gives(?: a quotient of)?|equals) *(\d+)[ ,;(:]*(?:with )?(?:and )?(?:a )?(?:remainder|rem\b|R\b)(?: of| is| =|:)* *(\d+)", line, re.I):
            a, b, q, r = map(int, m.groups())
            if b and max(a, b, q, r) < 10**30:
                found.append((f"({a} : Nat) = {b} * {q} + {r} ∧ ({r} : Nat) < {b}", a == b * q + r and r < b))
            rest = rest.replace(m[0], " ; ")
        found += [c[:2] for c in sums(rest)]
        for m in re.finditer(r"\b(GCD|LCM|greatest common divisor|least common multiple)[^\d\n]{0,25}(\d+)(?:,| and|, and) *(\d+)\)? *(?:=|is) *(\d+)(?![\d.*/+^]| *[-+*/^])", line, re.I):
            f = "gcd" if m[1].lower()[0] == "g" else "lcm"
            a, b, c = map(int, m.groups()[1:])
            if max(a, b, c) < 10**15 and a and b:
                import math
                found.append((f"Nat.{f} {a} {b} = {c}", getattr(math, f)(a, b) == c))
        for m in re.finditer(rf"\b({'|'.join(MONTHS)}) (\d+)(?:st|nd|rd|th)?,? (\d{{4}}),? (?:is|was|falls on|fell on|will be)(?: also)?(?: an?| on an?| on)? ({'|'.join(DAYS)})\b", line, re.I):
            mo, d, y, day = MONTHS.index(m[1].lower()) + 1, int(m[2]), int(m[3]), DAYS.index(m[4].lower())
            try:
                found.append((f"weekday {y} {mo} {d} = {day}", datetime.date(y, mo, d).weekday() == day))
            except ValueError:
                pass
    found += algebra(text, question)
    return list(dict.fromkeys(found))


def algebra(text, question):
    """Each equation in the working must follow from the one the puzzle gives. Only for 'Solve for e: 56 - 98*e = -1218'."""
    m = re.match(r"\s*(?:Solve|Find|Determine)[^\n:]*?\b([a-z])\b[^\n:]*: *([^=\n]+)=([^=\n]+)$", question.strip(), re.I)
    if not m:
        return
    v = m[1]

    def side(s):
        s = re.sub(rf"(?<=[\d)]) *(?=\b{v}\b|{v}\b)", "*", s.strip().rstrip(".,;"))
        if not re.fullmatch(rf"[\d\s.+\-*/(){v}]+", s) or len(s) > 100:
            raise Bad
        return tree(s)

    def line_(a, b):  # slope and height of a - b, checked to be a straight line
        f = [value(a, Fraction(x)) - value(b, Fraction(x)) for x in (0, 1, 2)]
        if f[2] - f[1] != f[1] - f[0]:
            raise Bad
        return f[1] - f[0], f[0]
    try:
        qa, qb = side(m[2]), side(m[3])
        k, c = line_(qa, qb)
        x = -c / k
    except (Bad, ZeroDivisionError):
        return
    given = f"({lean(qa)} : Rat) = {lean(qb)}"
    for s in re.finditer(rf"(?:^|(?<=[: ]))([-\d(){v}][-\d .+*/(){v}]*)=([-\d .+*/(){v}]+)(?=$|[ ,.;])", re.sub(r"(?m)^\s*(?:[-*]\s+|\d+[.)]\s+)", "", text), re.M):
        if v not in s[1] + s[2]:
            continue
        try:
            a, b = side(s[1]), side(s[2])
            line_(a, b)
            ok = value(a, x) == value(b, x)
            here = f"({x.numerator} / {x.denominator})"
            put = lambda n: f"({lean(n)} : Rat)".replace("v", here)
            yield (f"∀ v : Rat, {given} → ({lean(a)} : Rat) = {lean(b)}", True) if ok else (f"({put(qa)} = {put(qb)}) → ({put(a)} = {put(b)})", False)
        except (Bad, ZeroDivisionError):
            continue


def show(x, like):
    """The number x written the way the model wrote its own, or None if it has no exact short form."""
    places = len(like.split(".")[1]) if "." in like else 0
    if x.denominator == 1:
        return str(x.numerator)
    for p in range(places, 7):
        if (x * 10**p).denominator == 1:
            return f"{float(x):.{p}f}"
    return f"{float(x):.{places}f}" if places else None


def mend(text, wide=True):
    """(the text up to its first false step with that step put right, the claim that was false, where that step ended), or None.
    The rest of the answer is dropped, because it was built on the mistake."""
    at = 0
    for line in text.splitlines(keepends=True):
        spots = [(m.end(), "sum", m) for m in re.finditer(r"[=≈]\s*\$?(-?\d[\d,]*(?:\.\d+)?)(?![\d.,]*\d)(?!\s*[%*/+×÷^(]|\s+-)", line)]
        if wide:
            spots += [(f[0].end(), "fact", f) for f in facts(line) if not f[3]]
        spots += [(m.end(), "rem", m) for m in re.finditer(r"(\d+)[ ,;(:]*(?:with )?(?:and )?(?:a )?(?:remainder|rem|R)(?: of| is| =|:)* *(\d+)", line, re.I) if wide]
        spots += [(m.end(), "day", m) for m in re.finditer("|".join(DAYS), line, re.I) if wide]
        for end, kind, m in sorted(spots, key=lambda s: s[0]):
            if kind == "sum" and re.match(r"[ ,;(:]*(?:with |and |a )*(?:remainder|rem\b|R\b)", line[end:], re.I):
                continue
            tail = re.match(r"[^\w\-+*/=]{0,2}", line[end:])[0]  # so that the model does not go on adding digits
            if kind == "fact":
                m, good, *claim = m
                return (text[:at + m.start("said")] + good + line[m.end("said"):m.end()] + tail, tuple(claim), at + end + len(tail)) if good else None
            if kind == "sum":
                false = [c for c in sums(tidy(line[:end])) if not c[1]]
                if false:
                    good = show(false[-1][2], m[1].replace(",", ""))
                    return (text[:at + m.start(1)] + good + tail, false[-1][:2], at + end + len(tail)) if good else None
            else:
                false = [c for c in claims(line[:end]) if not c[1] and (c[0].startswith("weekday") if kind == "day" else ": Nat) = " in c[0])]
                if false and kind == "day":
                    y, mo, d = map(int, re.findall(r"\d+", false[-1][0])[:3])
                    return text[:at + m.start()] + DAYS[datetime.date(y, mo, d).weekday()].capitalize() + tail, false[-1], at + end + len(tail)
                if false:
                    a, b = map(int, re.findall(r"\d+", false[-1][0])[:2])
                    return text[:at + m.start(1)] + f"{a // b}" + line[m.end(1):m.start(2)] + f"{a % b}" + tail, false[-1], at + end + len(tail)
        at += len(line)
    return None


def write(claim):
    prop, true = claim
    return f"example : {prop} := by grind" if prop.startswith("∀") else f"example : {prop} := by decide +kernel" if true else f"example : ¬ ({prop}) := by decide +kernel"


def batch(chunk):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "steps.lean")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(HEAD + "\n".join(map(write, chunk)) + "\n")
        out = subprocess.run([LEAN, "-j2", "--json", path], capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=d,
                             creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    said = [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    if out.returncode not in (0, 1) or (out.returncode and not any(m["severity"] == "error" for m in said)):
        raise RuntimeError("Lean itself failed: " + (out.stderr or out.stdout)[-300:])
    first = HEAD.count("\n") + 1
    failed = {m["pos"]["line"] - first for m in said if m["severity"] == "error"}
    return [i not in failed for i in range(len(chunk))]


def prove(claims_, size=1500, at_once=1):  # one copy on two threads is no slower than four copies on all, and keeps the CPU cool
    """{claim: whether Lean's kernel confirmed the verdict on it}. A claim it does not confirm must not be acted on."""
    todo = list(dict.fromkeys(claims_))
    chunks = [todo[i:i + size] for i in range(0, len(todo), size)]
    with ThreadPoolExecutor(at_once) as pool:
        return {c: ok for chunk, oks in zip(chunks, pool.map(batch, chunks)) for c, ok in zip(chunk, oks)}
