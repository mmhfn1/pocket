# pocket

**A 1B-parameter model that teaches itself to reason better, by solving puzzles that code can mark.**

[Live dashboard](https://pocket.giridharkannan.com) · [Test your own models](#test-your-own-models) · [What it learnt, and what it didn't](#results)

It practises on endless generated puzzles, code marks every answer, and it learns from its own right and wrong attempts. A new version replaces the old one only if it does surely better on a fresh exam. No other model's answers are ever used for training.

It runs on two machines that take turns: a PC with an RTX 3090, and a small always-on mini PC (8 slow cores, 12 GB of memory, no usable graphics card) that carries on learning whenever the PC is off.

## Results

Granite 4.0 1B, after 20 rounds on the PC. The model never saw any of these puzzles in training.

| | Original | Trained |
|---|---|---|
| Kinds of puzzle it practises (fresh exam) | | **+16.8 points** (95% range 12.8 to 21.0) |
| Kinds it never practises | 50.5% | 45.5% |
| 60-puzzle race on the mini PC | 47% | **58%** |

**The catch:** it got better at what it practises, not at reasoning in general. On kinds it never practises it lost 5 points, most of them in letter counting. That is why those kinds are always reported separately, and why the exam includes a guard against forgetting.

**Correcting the working helps more.** Code reads each exact step in an answer (then sums, remainders, algebra and dates), and when one is false it is put right and the model carries on from there. On 1,800 saved first tries that took it from 32.2% to 42.1%; simply trying again gave 33.0%. This is the model plus a checker, on kinds it practises, not the model alone. Corrected answers are also training material now; whether that teaches the model to stop making those mistakes is not known yet.

## The study

**When does checking a small model's steps help it learn, and when doesn't it?** Several small models are each trained three times from the same start, on the same puzzles and with the same limit on lessons: once with every exact step checked and the verdict proved by Lean, once with only plain sums checked by code, and once with only the final answer marked. If checking is what helps, it should help most on puzzles whose steps can be checked.

The predictions and the analysis were fixed before the first run. Nothing is accepted, rejected or left out by its score. Seed 1 is a pilot, and seeds 2 to 4 decide. The pilot is done for all seven models and seeds 2 to 4 have been running since 2 January 2027, so there is no result yet. The [dashboard](https://pocket.giridharkannan.com) shows every run and every exam, keeps the pilot apart from the deciding seeds, and lets you download the scores. Averages over the deciding seeds appear there only when all 63 runs are in.

### The pilot

**Checking the steps did not help.** All three versions got better at the puzzles they practised, and marking only the answer did best on average.

| Practised puzzles, % right | Before | Lean | Sums | Answer only |
|---|---|---|---|---|
| Granite 4.0 1B | 33.8 | 41.7 | 39.1 | 44.0 |
| MiniCPM5 2B | 37.6 | 45.7 | 44.9 | 47.3 |
| Qwen3.5 2B | 35.5 | 47.5 | 47.3 | 47.3 |
| Qwen3.5 0.8B | 24.3 | 32.2 | 32.0 | 36.5 |
| LFM3 1.7B | 27.1 | 39.9 | 38.6 | 44.0 |
| Gemma 4 E2B | 37.9 | 42.1 | 45.1 | 45.3 |
| Ministral 3 3B | 40.8 | 43.6 | 41.5 | 44.1 |

| Average gap, in points | Lean against answer only | Sums against answer only | Lean against sums |
|---|---|---|---|
| Practised puzzles | -2.2 | -2.9 | +0.6 |
| Kinds never practised | +0.2 | -2.9 | +3.1 |
| School maths (GSM8K) | -1.2 | -1.5 | +0.2 |

- **Prediction 1, Lean helps more where steps can be checked:** it came out the other way, at -1.5 points (-3.0 to -0.1). Much of that is one model, Qwen3.5 0.8B.
- **Prediction 2, Lean beats sums where only Lean can see the mistake:** +2.1 points (-0.3 to +4.7), which could be chance.

Neither holds after correcting for two tests, and a pilot decides nothing. It is one run of each version, so the ranges do not show how much a run differs from the next. Answers stop at 400 tokens, and before training every model but Granite left 17 to 65% of the practised ones unfinished, so part of a gain may be shorter answers.

### The plan

The full plan will be published with the paper or before. Until then this is its SHA-256, put here before the first run of seeds 2 to 4, so that anyone can check later that it was not changed: `105db84d7a772c8607e5b313070731c51023fb85a341fde7ccf33a6aaee5a2d1`

[study.py](study.py) runs it and [findings.py](findings.py) prints every planned comparison.

## Test your own models

Any GGUF file that [llama.cpp](https://github.com/ggml-org/llama.cpp) can run, on Windows or Linux (macOS should work too, but nobody has tried it). No graphics card needed, and nothing leaves your machine. You need [uv](https://docs.astral.sh/uv/) and llama.cpp's `llama-server` on your PATH (or its location in `LLAMA_SERVER`).

```
git clone https://github.com/mmhfn1/pocket
cd pocket
uv sync
uv run pocket.py test my-model.gguf another.gguf
```

Each model gets the same 60 puzzles, so models tested months apart still compare. Stop it whenever you like; the same command carries on. Then:

```
uv run pocket.py test my-model.gguf --puzzles 200 --correct
uv run pocket.py scores
```

`--correct` runs the answers again with false steps put right, and shows how much that helps your model. Answers stop at 400 tokens, which is deliberate: this measures short, clear reasoning.

### Your own dashboard

```
uv run pocket.py dashboard
```

It opens http://localhost:8097 and updates live while models are being tested or trained. Only your own machine can reach it.

### Settings

| Variable | What it does |
|---|---|
| `LLAMA_SERVER` | Where `llama-server` is, if it isn't on your PATH |
| `LLAMA_ARGS` | Extra options for it, such as `-t 4` for four cores, or `--device none` to leave the graphics card out |
| `NEIGHBOUR` | Address of another llama.cpp server on the same machine whose work should go first |

## How a round works

1. **Practise.** 1,260 new puzzles of 30 kinds, 8 tries each, harder as it improves.
2. **Mark.** Code checks every answer, and Lean 4 proves each exact step in the working true or false. A right answer with a false step got there by luck, so it is not learnt from.
3. **Learn.** From pairs of its own answers, the better against the worse ([iterative reasoning preference optimisation](https://arxiv.org/abs/2404.19733)), in one LoRA add-on. Half of each update is kept, because whole ones forgot more than they taught.
4. **Exam.** Old and new sit the same 1,250 fresh puzzles, 480 of them kinds it never practises.
5. **Keep or bin.** The new version stays only if it is at least 95% surely better and has not forgotten the rest.

## Learning on the mini PC

Training a model this size normally needs a graphics card. [edge.py](edge.py) does it on two processor cores by changing only the last 8 of 40 layers. The others are read from disk one at a time, run once over every answer, and dropped, so the whole model is never in memory. The compressed model file is then edited in place. Its results are tested against the transformers library, and its file against llama.cpp's converter, byte for byte.

A round there is small (90 puzzles, 4 tries each), so most changes are too small to call. There are three verdicts: surely better becomes the champion, looking worse is dropped, and anything between keeps learning.

The two never train at once. While the PC trains it sends live numbers, and the mini PC waits for as long as they arrive. When the PC goes off, the mini PC carries on from the version it left; when the PC is back, it first fetches what was learnt meanwhile.

## Train on your own machine

The full trainer is written for Windows with an NVIDIA card; it has only been run on an RTX 3090.

1. `uv sync --extra train`
2. Put a base model from Hugging Face in `models/<name>` and set `BASE_MODEL=<name>` (default `granite`, for [Granite 4.0 1B](https://huggingface.co/ibm-granite/granite-4.0-1b)).
3. In `tools/`: a CUDA build of llama.cpp in `cuda/`, its source in `llama.cpp/` for the converter, and [Lean 4](https://github.com/leanprover/lean4/releases) in `lean/`.
4. `uv run mine.py`, and `uv run pocket.py dashboard` to watch.

### Keeping the PC cool

`.venv/Scripts/python guard.py` runs the study with a guard over it (`guard.py 1 2 3 4` for those seeds). It works on the CPU's fast cores, moves to the cooler, efficient ones at 85 °C, and goes back at 70 °C. If the PC still gets too hot, everything the study is running is frozen where it stands, and it carries on from the same point once it has cooled. Nothing is lost.

| | Freezes at | Carries on at |
|---|---|---|
| CPU | 93 °C | 70 °C |
| Graphics card | 83 °C | 65 °C |
| CPU power, only while its temperature can't be read | 130 W | after a rest |
| Free disk space | under 15 GB | 15 GB |

A pause lasts at least 30 seconds, and longer each time if they come close together, up to ten minutes. The CPU's temperature comes from [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor), open as administrator with Log Sensors on. It can leave thousands of small log files behind in its own folder; the guard reads only the newest, and the older ones can be deleted. Every reading goes to `run/guard.csv`, and the dashboard shows the last hour of temperatures, power and use, and whether the work is paused. The guard also gives llama.cpp only 2 processor threads: by default it can keep a dozen spinning while the graphics card does the work, and those made most of the heat. The limits and the cores it may use are at the top of [guard.py](guard.py) and suit an i7-14700K; change them for another CPU. It cannot prevent a power cut. Learning also waits until Windows has enough memory to spare, about 8 GB for a 1B to 2B model, so close other programs if the dashboard says it is waiting.

### Resting, and adding a mini PC

The trainer rests when the card is warm and whenever something fills the screen. To add a mini PC, put its ssh name in `run/mini.txt`, copy this folder there as `pocket-evolution`, and run `start.sh` on it. The mini PC's trainer supports Granite 4.0 1B only.

## Files

| | |
|---|---|
| [pocket.py](pocket.py) | Test models, show scores, open the dashboard |
| [puzzles.py](puzzles.py) | The puzzles, from [reasoning-gym](https://github.com/open-thought/reasoning-gym), and the marking |
| [bench.py](bench.py) | Races models under equal conditions |
| [mine.py](mine.py) | The trainer for the PC |
| [mini.py](mini.py), [edge.py](edge.py), [link.py](link.py) | The trainer for the mini PC, its learning code, and the handover |
| [proof.py](proof.py) | Reads the steps in an answer, corrects them, and has Lean prove them |
| [monitor.py](monitor.py), [dashboard.html](dashboard.html) | The live dashboard: training, the study, the race, and the state of the PC doing the work |
| [compare2.py](compare2.py), [proof_trial.py](proof_trial.py), [mend_trial.py](mend_trial.py) | The experiments behind the numbers above |
| [get.py](get.py), [study.py](study.py), [longer.py](longer.py), [findings.py](findings.py) | The study: its models, its runs, the second exam with room for longer answers, and its analysis |
| [guard.py](guard.py) | Runs the study on a PC with weak cooling: freezes it when the CPU or the graphics card is too hot and lets it carry on once cool |
| `test_*.py` | The tests; run each with `uv run` |

## Licence

Apache 2.0, see [LICENSE](LICENSE).
