"""Modal App for Phases 4–6: BF16 LoRA training, HEALTH_BENCH_50 eval, BF16 merge, and LiteRT export.

Usage (from /home/munal/Desktop/data_gen with .venv active):
  1. Upload dataset & eval set to Modal Volume v2:
     modal run phase4_modal/modal_app.py::upload_data

  2. Launch BF16 LoRA training on L40S (detached — safe to close laptop):
     modal run --detach phase4_modal/modal_app.py::train

  3. Evaluate base vs Epoch 1 vs final_adapter on HEALTH_BENCH_50:
     modal run phase4_modal/modal_app.py::eval_bench --checkpoint base
     modal run phase4_modal/modal_app.py::eval_bench --checkpoint final_adapter

  4. Merge winning adapter in BF16 (CPU, cheap) & push to Hugging Face:
     modal run --detach phase4_modal/modal_app.py::merge_and_push --checkpoint final_adapter --push

  5. Export merged BF16 model to LiteRT-LM (CPU):
     modal run --detach phase4_modal/modal_app.py::export_litert
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

APP_NAME = "gemma4-hausa-chew-sft"
VOL_NAME = "gemma4-hausa-vol"
VOL_MOUNT = "/vol"

ROOT = Path(__file__).resolve().parents[1]
P4_DIR = Path(__file__).resolve().parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, version=2, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.52.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "huggingface_hub>=0.28.0",
        "safetensors",
        "sentencepiece",
        "pyyaml",
    )
    .env({"HF_HOME": f"{VOL_MOUNT}/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(P4_DIR / "src"), remote_path="/app/src")
    .add_local_dir(str(P4_DIR / "config"), remote_path="/app/config")
)

litert_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("uv")
    .run_commands("uv pip install --system litert-torch-nightly")
    .env({"HF_HOME": f"{VOL_MOUNT}/hf_cache"})
    .add_local_dir(str(P4_DIR / "src"), remote_path="/app/src")
    .add_local_dir(str(P4_DIR / "config"), remote_path="/app/config")
)

litert_eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("litert-lm-api", "litert-lm", "pyyaml")
    .add_local_dir(str(P4_DIR / "src"), remote_path="/app/src")
    .add_local_dir(str(P4_DIR / "config"), remote_path="/app/config")
)


def _load_cfg() -> dict:
    import yaml

    return yaml.safe_load(Path("/app/config/train_config.yaml").read_text())


@app.local_entrypoint()
def upload_data() -> None:
    """Upload train.jsonl, val.jsonl, and hausa_health_bench_50.jsonl to Modal Volume v2."""
    files = {
        ROOT / "data/08_final/train.jsonl": "/data/train.jsonl",
        ROOT / "data/08_final/val.jsonl": "/data/val.jsonl",
        ROOT / "data/frozen_eval_sets/hausa_health_bench_50.jsonl": "/data/hausa_health_bench_50.jsonl",
    }
    for local in files:
        if not local.exists():
            raise SystemExit(f"Missing local file: {local}")
    with vol.batch_upload(force=True) as batch:
        for local, remote in files.items():
            print(f"Uploading {local.name} ({local.stat().st_size / 1e6:.2f} MB) -> {VOL_NAME}:{remote}")
            batch.put_file(str(local), remote)
    print("Upload complete!")


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=4,
    memory=32768,
    timeout=3600,
    secrets=[hf_secret],
    volumes={VOL_MOUNT: vol},
)
def _train_remote(run_name: str = "run_bf16_r32") -> dict:
    import sys

    sys.path.insert(0, "/app/src")
    from train_lora import run_training

    cfg = _load_cfg()
    hf_token = os.environ["HF_TOKEN"]
    out_dir = f"{VOL_MOUNT}/runs/{run_name}"
    summary = run_training(cfg, output_dir=out_dir, hf_token=hf_token)
    vol.commit()
    return summary


@app.local_entrypoint()
def train(run_name: str = "run_bf16_r32") -> None:
    summary = _train_remote.remote(run_name=run_name)
    print("Done! Base val_loss:", summary.get("base_eval_loss"), "| Final train_loss:", summary.get("train_loss"))
    print("Checkpoints on volume:", summary.get("checkpoints"))
    print("Final adapter:", summary.get("final_adapter"))


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=4,
    memory=24576,
    timeout=1800,
    secrets=[hf_secret],
    volumes={VOL_MOUNT: vol},
)
def _eval_remote(checkpoint: str = "final_adapter", run_name: str = "run_bf16_r32") -> dict:
    import sys

    sys.path.insert(0, "/app/src")
    from eval_post_sft import run_eval_bench

    cfg = _load_cfg()
    hf_token = os.environ["HF_TOKEN"]
    adapter_path = None if checkpoint == "base" else f"{VOL_MOUNT}/runs/{run_name}/{checkpoint}"
    out_dir = f"{VOL_MOUNT}/evals/{run_name}"
    metrics = run_eval_bench(cfg, adapter_path=adapter_path, tag=checkpoint, out_dir=out_dir, hf_token=hf_token)
    vol.commit()
    return metrics


@app.local_entrypoint()
def eval_bench(checkpoint: str = "final_adapter", run_name: str = "run_bf16_r32") -> None:
    metrics = _eval_remote.remote(checkpoint=checkpoint, run_name=run_name)
    print("Eval metrics:", metrics)
    print(f"Download CSV locally: modal volume get {VOL_NAME} /evals/{run_name}/eval_{checkpoint}.csv phase4_modal/eval_{checkpoint}.csv")


@app.function(
    image=train_image,
    cpu=8,
    memory=32768,
    timeout=1800,
    secrets=[hf_secret],
    volumes={VOL_MOUNT: vol},
)
def _merge_remote(checkpoint: str = "final_adapter", run_name: str = "run_bf16_r32", push: bool = False) -> str:
    import sys

    sys.path.insert(0, "/app/src")
    from merge_and_export import merge_bf16

    cfg = _load_cfg()
    hf_token = os.environ["HF_TOKEN"]
    adapter_path = f"{VOL_MOUNT}/runs/{run_name}/{checkpoint}"
    merged_dir = f"{VOL_MOUNT}/merged/{run_name}_{checkpoint}"
    out = merge_bf16(cfg, adapter_path=adapter_path, merged_dir=merged_dir, hf_token=hf_token, push_to_hub=push)
    vol.commit()
    return out


@app.local_entrypoint()
def merge_and_push(checkpoint: str = "final_adapter", run_name: str = "run_bf16_r32", push: bool = False) -> None:
    out = _merge_remote.remote(checkpoint=checkpoint, run_name=run_name, push=push)
    print("Merged BF16 checkpoint saved on volume at:", out)


@app.function(
    image=litert_image,
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def _export_litert_remote(merged_subdir: str = "run_bf16_r32_final_adapter") -> str:
    import sys

    sys.path.insert(0, "/app/src")
    from merge_and_export import export_litert_hf

    merged_dir = f"{VOL_MOUNT}/merged/{merged_subdir}"
    export_dir = f"{VOL_MOUNT}/litert/{merged_subdir}"
    out = export_litert_hf(merged_dir=merged_dir, export_dir=export_dir)
    vol.commit()
    return out


@app.local_entrypoint()
def export_litert(merged_subdir: str = "run_bf16_r32_final_adapter") -> None:
    out = _export_litert_remote.remote(merged_subdir=merged_subdir)
    print("LiteRT export saved on volume at:", out)
    print(f"Download locally: modal volume get {VOL_NAME} /litert/{merged_subdir} phase4_modal/litert_out")


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=4,
    memory=24576,
    timeout=1800,
    secrets=[hf_secret],
    volumes={VOL_MOUNT: vol},
)
def _eval_mcq_remote(merged_subdir: str = "run_bf16_r32_final_adapter") -> dict:
    import sys

    sys.path.insert(0, "/app/src")
    from eval_mcq import run_mcq_eval

    hf_token = os.environ["HF_TOKEN"]
    model_path = f"{VOL_MOUNT}/merged/{merged_subdir}"
    out_dir = f"{VOL_MOUNT}/evals/{merged_subdir}"
    res = run_mcq_eval(model_path=model_path, out_dir=out_dir, hf_token=hf_token)
    vol.commit()
    return res


@app.local_entrypoint()
def eval_mcq(merged_subdir: str = "run_bf16_r32_final_adapter") -> None:
    res = _eval_mcq_remote.remote(merged_subdir=merged_subdir)
    print("MCQ Results:", res)


@app.function(
    image=train_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    secrets=[hf_secret],
    volumes={VOL_MOUNT: vol},
)
def _push_litert_remote(
    repo_id: str,
    merged_subdir: str = "run_bf16_r32_final_adapter",
    readme_text: str = "",
    private: bool = False,
) -> str:
    from huggingface_hub import HfApi

    litert_dir = Path(f"{VOL_MOUNT}/litert/{merged_subdir}")
    if readme_text:
        (litert_dir / "README.md").write_text(readme_text, encoding="utf-8")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(litert_dir), repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"


@app.local_entrypoint()
def push_litert(
    repo: str = "munahl/gemma-4-E4B-it-hau-en-48k-chew-sft-litertlm",
    merged_subdir: str = "run_bf16_r32_final_adapter",
    public: bool = True,
) -> None:
    readme_path = P4_DIR / "MODEL_CARD_LITERT_README.md"
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    url = _push_litert_remote.remote(
        repo_id=repo,
        merged_subdir=merged_subdir,
        readme_text=readme_text,
        private=not public,
    )
    print("Pushed LiteRT-LM model + README.md to:", url)


@app.function(
    image=litert_eval_image,
    cpu=8,
    memory=16384,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def _eval_litert_remote(
    merged_subdir: str = "run_bf16_r32_final_adapter",
    run_name: str = "run_bf16_r32",
    limit: int = 50,
) -> dict:
    import sys

    sys.path.insert(0, "/app/src")
    from eval_litert import run_litert_eval

    cfg = _load_cfg()
    model_path = f"{VOL_MOUNT}/litert/{merged_subdir}/model.litertlm"
    out_dir = f"{VOL_MOUNT}/evals/{run_name}"
    metrics = run_litert_eval(cfg, model_path=model_path, out_dir=out_dir, limit=limit, max_num_tokens=512)
    vol.commit()
    return metrics


@app.local_entrypoint()
def eval_litert(
    merged_subdir: str = "run_bf16_r32_final_adapter",
    run_name: str = "run_bf16_r32",
    limit: int = 50,
) -> None:
    metrics = _eval_litert_remote.remote(merged_subdir=merged_subdir, run_name=run_name, limit=limit)
    print("INT4 LiteRT-LM Eval Metrics:", metrics)
    print(f"Download CSV locally: modal volume get --force {VOL_NAME} /evals/{run_name}/eval_litert_int4.csv phase4_modal/eval_litert_int4.csv")

