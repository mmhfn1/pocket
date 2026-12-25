"""Writes status.html from the trainer's log. mine.py calls it after every round; by hand: python report.py base"""
import html, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
CSS = """:root{color-scheme:light dark;--line:#8886;--win:#1a7f5a;--miss:#8a8a8a}
@media(prefers-color-scheme:dark){:root{--win:#4cc798}}
body{font:16px/1.55 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2rem}.big{font-size:1.15rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}.wide{overflow-x:auto}
td,th{padding:.35rem .6rem;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
td:first-child,th:first-child,td.l,th.l{text-align:left}.win{color:var(--win);font-weight:600}
pre{white-space:pre-wrap;border-left:3px solid var(--line);padding-left:1rem}svg{width:100%;height:auto}"""


def chart(points, label):
    """One line of (round, value), as SVG. Values start at zero so small wobbles don't look like leaps."""
    if len(points) < 2:
        return "<p>The chart appears after two checks.</p>"
    top, a, b = max(v for _, v in points) * 1.1 or 1, points[0][0], points[-1][0]
    xy = [(60 + 820 * (n - a) / (b - a), 210 - 180 * v / top) for n, v in points]
    dots = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4" fill="var(--win)"><title>round {n}: {v}</title></circle>'
                   for (x, y), (n, v) in zip(xy, points))
    line = " ".join(f"{x:.0f},{y:.0f}" for x, y in xy)
    return (f'<svg viewBox="0 0 900 240" role="img" aria-label="{label}, from {points[0][1]} to {points[-1][1]}">'
            f'<line x1="60" y1="210" x2="880" y2="210" stroke="var(--line)"/><polyline points="{line}" fill="none" '
            f'stroke="var(--win)" stroke-width="2"/>{dots}<g fill="currentColor" font-size="13"><text x="60" y="230">round {a}'
            f'</text><text x="880" y="230" text-anchor="end">round {b}</text><text x="52" y="{xy[0][1] + 4:.0f}" '
            f'text-anchor="end">{points[0][1]}</text><text x="52" y="214" text-anchor="end">0</text></g></svg>')


def page(rounds, checks, samples):
    e, pct = html.escape, lambda x: f"{100 * x:.0f}%"
    wins = sum(r["won"] for r in rounds)
    out = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
           f"<title>Pocket evolution</title><style>{CSS}</style><h1>Pocket evolution</h1>"]
    if checks:
        a, b = checks[0], checks[-1]
        out.append(f"<p class=big>Right answers per minute on the mini PC: <b>{a['per_min']}</b> at the start, <b>{b['per_min']}</b> now. "
                   f"Accuracy {pct(a['right'])} to {pct(b['right'])}, words per answer (tokens) {a['tokens']} to {b['tokens']}.</p>"
                   f"<p>Measured on a locked exam of {b['n']} puzzles that is never trained on. That time is estimated from "
                   f"token counts and the speed measured there.</p>")
        out.append("<h2>Locked exam: right answers per minute on the mini PC</h2>" + chart([(c["round"], c["per_min"]) for c in checks],
                                                                             "Right answers per minute on the mini PC"))
        out.append("<h2>Locked exam: right answers, %</h2>" + chart([(c["round"], round(100 * c["right"])) for c in checks], "Percent right"))
        kinds = sorted(b["by_task"])
        avg = lambda c, new: pct(sum(v for k, v in c["by_task"].items() if (k in c["unseen"]) == new) /
                                 sum((k in c["unseen"]) == new for k in c["by_task"]))
        out.append(f"<p>Kinds it practises: {avg(a, False)} to {avg(b, False)}. Kinds it never practises, which show whether it "
                   f"is getting smarter overall: {avg(a, True)} to {avg(b, True)}.</p>")
        out.append("<h2>Locked exam by puzzle type</h2><div class=wide><table><tr><th>type<th>start<th>now</tr>" + "".join(
            f"<tr><td>{e(k.replace('_', ' '))}{' (never trained on)' if k in b['unseen'] else ''}<td>{pct(a['by_task'][k])}"
            f"<td>{pct(b['by_task'][k])}</tr>" for k in kinds) + "</table></div>")
    out.append(f"<h2>Rounds: {len(rounds)} run, {wins} accepted</h2><p>Each round's exam is new, and its puzzles get harder as "
               "the model improves, so compare old with new within a row, not between rows. Guard: kinds it never practises, to catch forgetting.</p><div class=wide><table><tr><th>"
               "round<th>right<th>new<th>tokens<th>new<th>per min<th>new<th>surely more right<th>surely quicker<th>guard<th>new<th class=l>verdict<th class=l>recipe by<th>min</tr>")
    for r in reversed(rounds[-60:]):
        new = [pct(r["new_right"]), r["new_tokens"], r["new_per_min"], pct(r["chance_right"]), pct(r["chance"]), pct(r["guard"]), pct(r["new_guard"])] if "guard" in r else ["–"] * 7
        out.append(f"<tr><td>{r['round']}<td>{pct(r['right'])}<td>{new[0]}<td>{r['tokens']}<td>{new[1]}<td>{r['per_min']}"
                   f"<td>{new[2]}<td>{new[3]}<td>{new[4]}<td>{new[5]}<td>{new[6]}<td class='l{' win' if r['won'] else ''}'>{'accepted' if r['won'] else 'rejected'}"
                   f"<td class=l>{e(r['by'])}<td>{r['minutes']}</tr>")
    out.append("</table></div>")
    if samples:
        s = samples[-1]
        out.append(f"<h2>The same puzzle, before and after</h2><p>{e(s['question'])}</p>")
        out += [f"<h3>{e(w)} ({s[k]['tokens']} tokens, {'right' if s[k]['right'] else 'wrong'})</h3><pre>{e(s[k]['text'])}</pre>"
                for w, k in (("Before", "before"), ("Now", "now"))]
    out.append(f"<p>Updated {time.strftime('%d %B %Y, %H:%M')}</p></html>")
    return "".join(out)


def rows(run, name):
    path = os.path.join(run, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write(run):
    with open(os.path.join(HERE, "status.html"), "w", encoding="utf-8") as f:
        f.write(page(rows(run, "log.jsonl"), rows(run, "checks.jsonl"), rows(run, "samples.jsonl")))


if __name__ == "__main__":
    write(os.path.join(HERE, "run", sys.argv[1]))
