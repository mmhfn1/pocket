"""Reading steps out of answers, and Lean's verdict on them. Run: .venv/Scripts/python test_proof.py"""
from proof import claims, mend, prove

truth = lambda text, q="": [t for _, t in claims(text, q)]
assert truth("98 * 13 = 1274, then 1274 - 56 = 1218.") == [True, True] and truth("7 × 8 = 54") == [False]
assert truth("22 crabs x 10 legs = 220 legs") == [True] and truth("120 emails * 20% = 24 emails") == [True]
assert truth("3 * 125 + 3 * 25 + 4 * 5 + 4 = 375 + 75 + 20 + 4 = 494") == [True, False]
assert truth("20 + 5 = 25 + 3 = 28") == [True, True] and truth("10 / 3 = 3.33") == [True] and truth("10 / 3 = 3.43") == [False]
assert truth("306 ÷ 2 = 153, remainder 0") == [True] and truth("195 ÷ 26 = 7 remainder 19") == [False]
assert truth("0xf4b4 = 58876\n55493 - 58876 = -2973") == [False, False] and truth("5900 = 2^2 * 5^3 * 59") == [False]
assert truth("October 1, 2022 is a Sunday.") == [False] and truth("October 28, 2022 was a Friday") == [True]
assert truth("The GCD of 280 and 64 is 8") == [True] and truth("gcd(280, 64) = 4") == [False]
Q = "Solve for e: 56 - 98*e = -1218"
assert truth("56 - 98e = -1218\n-98e = -1218 - 56\n-98e = -1274\ne = 13", Q)[-3:] == [True, True, True]
assert truth("98e = 1218 + 56\ne = 14", Q)[-1] is False
assert truth("Step 1: 5. 2 ** 9 is big, x = 13, 3x + 5 = 20, 1/0 = 3, 29 / 7 = 4, version 2.5 of 3") == []  # nothing exact to judge
assert claims("1 = 1\" := by exact sorry #eval IO.Process.exit 3") == []  # an answer's own words never reach Lean

assert truth("2520 / 252 = 252o / 252") == []  # half a side is no side
assert truth("73e - 85 + 85 = 1375 + 85 = 1460") == [True] and truth("from January 1 to February 3 = 31 + 2 = 33") == [True]
assert truth("-60*v / -60 = -4560 / -60") == truth("48 minutes + 37 minutes = 4 hours 25 minutes") == truth("0x3112 = 11000100010010") == []
assert mend("First 7 * 8 = 54.\nThen 54 + 1 = 55")[0] == "First 7 * 8 = 56.\n"
assert mend("28 - 37 = -9\n-9 + 72 = 62  \nso 62")[0] == "28 - 37 = -9\n-9 + 72 = 63  "
assert mend("7.8 + 0.6 = 8.5\n")[0] == "7.8 + 0.6 = 8.4\n" and mend("711 * 698 = 497,478, next")[0] == "711 * 698 = 496278 "
assert mend("195 ÷ 26 = 7 remainder 19\nso")[0] == "195 ÷ 26 = 7 remainder 13\n" and mend("October 1, 2022 is a Sunday.")[0] == "October 1, 2022 is a Saturday."
assert mend("7 * 8 = 56, 10 / 3 = 3.33, fine") is None

text = "7 * 8 = 54\n306 / 2 = 153 remainder 0\n10 / 3 = 3.33\nOctober 1, 2022 is a Saturday\ngcd(280, 64) = 4\n0.1 + 0.2 = 0.3\n" + "98e = 1274\ne = 14"
got = claims(text, Q)
assert len(got) == 8 and all(prove(got).values()), prove(got)
assert not any(prove([(p, not t) for p, t in got if not p.startswith("∀")]).values())  # a wrong verdict is never confirmed
# statements that are not equations: (text, true?, how it should read once mended)
for text, ok, mended in [
        ("-49.7 is less than -28, so out", True, None), ("-59 is greater than -28, so in", False, "-59 is less than -28"),
        ("- 211: Prime.", True, None), ("- 209: Prime.", False, "- 209: not prime"), ("91 is not prime", True, None), ("97 is not a prime", False, "97 is prime"),
        ("205: Divisible by 5 and 41. Not prime", True, None), ("207: Divisible by 3 and 11.", False, None), ("221 is divisible by 7", False, "221 is not divisible by 7"),
        ("0xdb91 >> 0x1 = 0xdb8", False, "0xdb91 >> 0x1 = 0x6dc8"), ("12 & 10 = 8", True, None),
        ("The binary representation of 866 is 1101100010", True, None), ("866 in binary is 11011000110.", False, "866 in binary is 1101100010"),
        ("From 18:40 to 21:28 is 2 hours and 48 minutes.", True, None), ("From 18:40 to 21:28 is 3 hours and 8 minutes.", False, "From 18:40 to 21:28 is 2 hours and 48 minutes")]:
    got = claims(text)
    assert [c[1] for c in got] == [ok], (text, got)
    assert all(prove(got).values()), (text, got)
    fixed = mend(text)
    assert (fixed is None) if mended is None else fixed[0].rstrip(". ,") == mended, (text, fixed)
    assert fixed is None or not mend(fixed[0]) and text[:fixed[2]].startswith(text[:10])
assert not claims("Check if 209 is prime") and not claims("5 + 3 is less than 4") and not claims("2 is a prime factor")
assert claims("3 + 4 = 8 and 9 is less than 2", wide=False) == claims("3 + 4 = 8") and mend("9 is less than 2", wide=False) is None
print("ok")
