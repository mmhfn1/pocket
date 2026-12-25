"""The mini PC's own learning code, held to the transformers library and the PC's converter. Needs the base model and a trained
version. Run: .venv/Scripts/python test_edge.py (about a minute)"""
import json, os, tempfile
import numpy as np
import torch
import sys
sys.path.insert(0, "tools/llama.cpp/gguf-py")
import edge, mine

with open(os.path.join(mine.RUN, "state.json"), encoding="utf-8") as f:
    addon = os.path.join(mine.RUN, json.load(f)["champion"])
torch.set_num_threads(6)
tok = mine.tokenizer()
q, good, bad = (tok(t, add_special_tokens=False).input_ids for t in ("What is 12 + 30?\n", "12 + 30 = 42\nAnswer: 42", "12 + 30 = 52\nAnswer: 52"))
rows = [(q, good, bad), (q, good, bad[:5])]

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    # the same words must be as likely as transformers says, through every layer
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(mine.BASE, dtype=torch.float32), addon)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([q + good])).logits[0].float()
        want = float(logits.log_softmax(-1)[range(len(q) - 1, len(q + good) - 1), good].sum())
        net = edge.Net(mine.BASE, addon)
        net.last, x = net.w["model.norm.weight"], net.start(q + good)
        for i in range(net.n):
            x = net.run(x, net.layer(i))
        got = float(net.score(x, [], q + good, len(q)))
    assert abs(got - want) < 0.02, (got, want)
    del model, logits, net, x

    # unchanged weights must give back the converter's own file, byte for byte
    old = os.path.join(mine.RUN, os.path.basename(addon) + ".gguf")
    edge.refile(mine.BASE, addon, old, os.path.join(d, "same.gguf"), top=2)
    with open(old, "rb") as a, open(os.path.join(d, "same.gguf"), "rb") as b:
        while x := a.read(1 << 24):
            assert x == b.read(1 << 24)

    # practice must widen the gap between the better and the worse answer, and touch nothing but the last layers
    seen, out = [], os.path.join(d, "round-x")
    for source in (addon, out + "-1", out + "-2"):
        to = out + f"-{len(seen) + 1}"
        gap = []
        edge.learn(mine.BASE, source, to, rows, lambda g, b, was, n: gap.append(float(g - b)) or mine.push(g, b, was, n), 3e-4, 1, group=1, top=2)
        seen.append(gap[0])
    assert seen[0] < seen[1] < seen[2], seen
    a, b = (edge.Store(os.path.join(p, "adapter_model.safetensors")) for p in (addon, out + "-1"))
    moved = {int(n.split(".")[4]) for n in a.at if not np.array_equal(a.raw(n), b.raw(n))}
    assert moved == {38, 39}, moved
    del a, b
print("ok")
