"""Phase 5: Clean BF16 LoRA merge, optional HF push, and LiteRT-LM export."""
from __future__ import annotations

import subprocess
from pathlib import Path


def merge_bf16(cfg: dict, adapter_path: str, merged_dir: str, hf_token: str, push_to_hub: bool = False) -> str:
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from transformers import AutoTokenizer, Gemma4ForCausalLM

    base_id = cfg["base_model_id"]
    print(f"Reloading BF16 base {base_id} and merging adapter {adapter_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_id, token=hf_token)
    model = Gemma4ForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        token=hf_token,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()

    out = Path(merged_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    print(f"Saved clean BF16 merged checkpoint to {out}")

    if push_to_hub:
        repo = cfg["output_hf_repo"]
        private = bool(cfg.get("output_hf_private", True))
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=repo, private=private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="model")
        print(f"Pushed merged BF16 model to https://huggingface.co/{repo}")
    return str(out)


def export_litert_hf(merged_dir: str, export_dir: str) -> str:
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "litert-torch",
        "export_hf",
        f"--model={merged_dir}",
        f"--output_dir={export_dir}",
        "--externalize_embedder",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    files = [f"{p.name} ({p.stat().st_size / 1e6:.1f} MB)" for p in sorted(out.iterdir()) if p.is_file()]
    print("Exported LiteRT files:", files)
    return str(out)

