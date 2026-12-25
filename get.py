"""Downloads the study's models at fixed versions, and marks each READY only when every file matches its published checksum.
Usage: .venv/Scripts/python get.py [model ...]"""
import hashlib, os, sys

from huggingface_hub import HfApi, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"granite": ("ibm-granite/granite-4.0-1b", None),
          "minicpm5-2b": ("openbmb/MiniCPM5-2B", "d51d4c66ed6602a87bb6db31e61f0517e04cac22"),
          "qwen3.5-2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
          "qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
          "lfm3-1.7b": ("LiquidAI/LFM3-1.7B", "f72dfe953f534820b0cbbbff63b003fd2d43ced5"),
          "gemma-4-e2b": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
          "ministral-3-3b": ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "ef287ce8b4b5f858eaf679e9d6402265beb8624f")}
WANTED = ["*.safetensors", "*.json", "*.jinja", "*.txt", "LICENSE*"]  # never the model's own Python files


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for name in sys.argv[1:] or MODELS:
    (repo, version), folder = MODELS[name], os.path.join(HERE, "models", name)
    if os.path.exists(os.path.join(folder, "READY")):
        continue
    snapshot_download(repo, revision=version, local_dir=folder, allow_patterns=WANTED, ignore_patterns=["consolidated*"])
    big = [s for s in HfApi().model_info(repo, revision=version, files_metadata=True).siblings if s.lfs and s.rfilename.endswith(".safetensors") and not s.rfilename.startswith("consolidated")]
    bad = [s.rfilename for s in big if sha(os.path.join(folder, s.rfilename)) != s.lfs.sha256]
    if bad or not big:
        sys.exit(f"{name}: {bad or 'no weights'} did not arrive whole")
    with open(os.path.join(folder, "READY"), "w") as f:
        f.write(f"{repo} {version}\n")
    print(name, "ready,", len(big), "weight files checked", flush=True)
