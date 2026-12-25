"""Learning on a processor with a few GB of memory: what lets the mini PC train the same model the PC does.

Only the add-on (LoRA) of the last TOP layers learns. The layers below never change, so each is read from disk, run once over
every answer and forgotten: one layer is in memory at a time. Then the last layers train on those saved results. The add-on and
the compressed model file are copied and only the numbers that changed are rewritten, so no step needs the whole model at once.

Plain torch for Granite 4.0 1B (attention layers only); test_edge.py holds it to the transformers library's own answer.
"""
import json, os, random, shutil, statistics, time

import numpy as np
import torch
import torch.nn.functional as F

TOP = 8
PARTS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "shared_mlp.input_linear", "shared_mlp.output_linear")


class Store:
    """A safetensors file, read a piece at a time."""

    def __init__(self, path, mode="r"):
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.at = json.loads(f.read(n))
        self.at.pop("__metadata__", None)
        self.data = np.memmap(path, np.uint8, mode, offset=8 + n)

    def raw(self, name):
        a, b = self.at[name]["data_offsets"]
        return self.data[a:b]

    def __getitem__(self, name):
        kind = {"BF16": torch.bfloat16, "F32": torch.float32}[self.at[name]["dtype"]]
        return torch.frombuffer(bytearray(self.raw(name)), dtype=kind).reshape(self.at[name]["shape"]).float()


def lora(part, layer, side):
    return f"base_model.model.model.layers.{layer}.{part}.lora_{side}.weight"


class Net:
    def __init__(self, base, addon):
        with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
            self.c = json.load(f)
        self.w = Store(os.path.join(base, "model.safetensors"))
        self.a = Store(os.path.join(addon, "adapter_model.safetensors"))
        self.n, self.head = self.c["num_hidden_layers"], self.c["hidden_size"] // self.c["num_attention_heads"]
        self.words = self.w["model.embed_tokens.weight"]  # also turns results back into words

    def layer(self, i, learn=False):
        """One layer's numbers. learn keeps the add-on apart so that it can change; otherwise it is folded in."""
        p = f"model.layers.{i}."
        out = {"in": self.w[p + "input_layernorm.weight"], "post": self.w[p + "post_attention_layernorm.weight"]}
        for part in PARTS:
            w, a, b = self.w[p + part + ".weight"], self.a[lora(part, i, "A")], self.a[lora(part, i, "B")]
            out[part] = (w, a.requires_grad_(), b.requires_grad_()) if learn else (w.addmm_(b, a), None, None)
        return out

    def norm(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.c["rms_norm_eps"]) * w

    def run(self, x, l):
        """x: (words, width) for one answer."""
        c, n = self.c, len(x)
        go = lambda part, v: F.linear(v, l[part][0]) + (F.linear(F.linear(v, l[part][1]), l[part][2]) if l[part][1] is not None else 0)
        turn = torch.outer(torch.arange(n).float(), 1 / c["rope_theta"] ** (torch.arange(0, self.head, 2).float() / self.head)).repeat(1, 2)
        cos, sin = turn.cos(), turn.sin()

        def heads(v, spin=True):
            v = v.view(n, -1, self.head).transpose(0, 1)
            return v * cos + torch.cat((-v[..., self.head // 2:], v[..., :self.head // 2]), -1) * sin if spin else v
        h = self.norm(x, l["in"])
        q, k, v = heads(go(PARTS[0], h)), heads(go(PARTS[1], h)), heads(go(PARTS[2], h), False)
        k, v = (t.repeat_interleave(len(q) // len(t), 0) for t in (k, v))
        h = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, scale=c["attention_multiplier"])[0]
        x = x + go(PARTS[3], h.transpose(0, 1).reshape(n, -1)) * c["residual_multiplier"]
        a, b = go(PARTS[4], self.norm(x, l["post"])).chunk(2, -1)
        return x + go(PARTS[5], F.silu(a) * b) * c["residual_multiplier"]

    def start(self, ids):
        return self.words[ids] * self.c["embedding_multiplier"]

    def score(self, x, layers, ids, start):
        """How likely the model finds the words from place start on: the sum of their log chances."""
        for l in layers:
            x = self.run(x, l)
        x = self.norm(x[start - 1:-1], self.last)
        return -F.cross_entropy(F.linear(x, self.words) / self.c["logits_scaling"], torch.tensor(ids[start:]), reduction="sum")


def learn(base, addon, out, rows, loss_of, lr, seed, group=4, top=TOP, turn=lambda **now: None):
    """rows: [(question words, better answer's, worse answer's)]. Saves the changed add-on in folder out. turn is called between
    small pieces of work: it may wait, or stop everything by raising. Returns (mean loss, words trained on, steps)."""
    torch.manual_seed(seed)
    net, low = Net(base, addon), 0
    net.last, low = net.w["model.norm.weight"], net.n - top
    texts = [q + a for q, *two in rows for a in two]
    with torch.no_grad():
        xs, t0 = [net.start(t) for t in texts], time.time()
        for i in range(low):
            l = net.layer(i)
            for k, x in enumerate(xs):
                turn(stage="learning: the layers that stay fixed", done=i * len(xs) + k + 1, total=low * len(xs), started=t0)
                xs[k] = net.run(x, l)
    layers = [net.layer(i, True) for i in range(low, net.n)]
    named = [(lora(part, low + i, side), l[part][k]) for i, l in enumerate(layers) for part in PARTS for k, side in ((1, "A"), (2, "B"))]
    opt = torch.optim.AdamW([p for _, p in named], lr=lr, weight_decay=0.0)
    was, t0 = [], time.time()
    with torch.no_grad():
        for k, (q, good, bad) in enumerate(rows):
            turn(stage="learning: first look at the pairs", done=k + 1, total=len(rows), started=t0)
            g, b = (float(net.score(xs[2 * k + j], layers, texts[2 * k + j], len(q))) for j in (0, 1))
            was.append(g - b)
    order, losses, gaps, used, steps, t0 = list(range(len(rows))), [], [], 0, [], time.time()
    random.Random(seed).shuffle(order)
    for k, i in enumerate(order):
        turn(stage="learning", done=len(steps), total=-(-len(rows) // group), started=t0, trained=used)
        q, good, bad = rows[i]
        # The gap's slope is the same whether both answers are held at once or one after the other; one at a time halves the memory
        with torch.no_grad():
            b = net.score(xs[2 * i + 1], layers, texts[2 * i + 1], len(q))
        g = net.score(xs[2 * i], layers, texts[2 * i], len(q))
        loss = loss_of(g, b, was[i], len(good))
        size = min(group, len(order) - k // group * group)
        (loss / size).backward()
        b = net.score(xs[2 * i + 1], layers, texts[2 * i + 1], len(q))
        (loss_of(g.detach(), b, was[i], len(good)) / size).backward()
        losses.append(loss.item())
        gaps.append(float(g - b))
        used += len(texts[2 * i]) + len(texts[2 * i + 1])
        if k % group == group - 1 or k + 1 == len(order):
            grad = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps.append({"round": seed, "step": len(steps) + 1, "steps": -(-len(rows) // group), "loss": round(statistics.mean(losses[-size:]), 4),
                          "prefers": round(sum(x > 0 for x in gaps[-size:]) / size, 3), "grad": round(float(grad), 3), "lr": lr, "tokens": used, "at": time.time()})
            turn(step=steps[-1])
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(addon, out)
    new = Store(os.path.join(out, "adapter_model.safetensors"), "r+")
    for name, p in named:
        new.raw(name)[:] = np.frombuffer(p.detach().contiguous().numpy().tobytes(), np.uint8)
    new.data.flush()
    return statistics.mean(losses), used, steps


def refile(base, addon, old, new, top=TOP):
    """Writes the compressed model file for addon: a copy of old, which differs from it only in the last layers, with those redone."""
    import gguf
    from gguf.quants import quantize
    net = Net(base, addon)
    shutil.copyfile(old, new + ".tmp")
    spots = {t.name: t for t in gguf.GGUFReader(new + ".tmp", "r+").tensors}

    def shuffled(w, heads):  # llama.cpp keeps these two in another order
        return w.reshape(heads, 2, len(w) // heads // 2, -1).swapaxes(1, 2).reshape(w.shape)
    for i in range(net.n - top, net.n):
        l = {part: v[0].bfloat16().float() for part, v in net.layer(i).items() if part in PARTS}  # rounded as the converter does
        q, k, v, o, up, down = (l[p] for p in PARTS)
        for name, w in (("attn_q", shuffled(q, net.c["num_attention_heads"])), ("attn_k", shuffled(k, net.c["num_key_value_heads"])),
                        ("attn_v", v), ("attn_output", o), ("ffn_gate", up.chunk(2)[0]), ("ffn_up", up.chunk(2)[1]), ("ffn_down", down)):
            t = spots[f"blk.{i}.{name}.weight"]
            t.data[:] = quantize(w.contiguous().numpy(), t.tensor_type)
    del spots, t
    os.replace(new + ".tmp", new)
