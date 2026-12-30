"""Phase 4: BF16 LoRA fine-tuning for trimmed 48K text-only Gemma 4 E4B on Modal L40S/A100."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Gemma4ForCausalLM, Trainer, TrainingArguments

from formatting import DataCollatorForMaskedSFT, tokenize_and_mask


def load_jsonl_dataset(path: str, tokenizer, max_seq_len: int) -> Dataset:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            feat = tokenize_and_mask(tokenizer, obj["messages"], max_seq_len=max_seq_len)
            # Sanity: at least one supervised assistant token
            if any(lbl != -100 for lbl in feat["labels"]):
                records.append(feat)
    return Dataset.from_list(records)


def run_training(cfg: dict, output_dir: str, hf_token: str) -> dict:
    base_id = cfg["base_model_id"]
    print(f"Loading tokenizer & BF16 model from {base_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_id, token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Gemma4ForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    )
    model.config.use_cache = False

    lcfg = cfg["lora"]
    lora_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        bias=lcfg["bias"],
        target_modules=lcfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Verify no vision/audio towers exist or are trainable
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in trainable_names if any(k in n.lower() for k in ("vision", "audio", "embed_tokens"))]
    assert not bad, f"Unexpected trainable params: {bad[:5]}"

    max_len = cfg["data"]["max_seq_len"]
    train_ds = load_jsonl_dataset(cfg["data"]["train_file"], tokenizer, max_len)
    val_ds = load_jsonl_dataset(cfg["data"]["val_file"], tokenizer, max_len)
    print(f"Prepared datasets: train={len(train_ds)}, val={len(val_ds)}")

    tcfg = cfg["training"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    eff_bs = int(tcfg["per_device_train_batch_size"]) * int(tcfg["gradient_accumulation_steps"])
    total_steps = max(1, (len(train_ds) // eff_bs) * int(tcfg["num_train_epochs"]))
    warmup_steps = max(1, int(total_steps * float(tcfg.get("warmup_ratio", 0.05))))

    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        max_grad_norm=float(tcfg["max_grad_norm"]),
        bf16=bool(tcfg["bf16"]),
        gradient_checkpointing=bool(tcfg["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(tcfg["logging_steps"]),
        eval_strategy=tcfg["eval_strategy"],
        save_strategy=tcfg["save_strategy"],
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to="none",
        seed=int(tcfg["seed"]),
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForMaskedSFT(pad_token_id=tokenizer.pad_token_id),
    )

    # Evaluate base model val loss before step 0
    base_eval = trainer.evaluate()
    print(f"Base (pre-SFT) val_loss: {base_eval.get('eval_loss'):.4f}")

    train_res = trainer.train()
    final_adapter = out / "final_adapter"
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    summary = {
        "base_eval_loss": base_eval.get("eval_loss"),
        "train_loss": train_res.training_loss,
        "log_history": trainer.state.log_history,
        "checkpoints": sorted(str(p) for p in out.glob("checkpoint-*")),
        "final_adapter": str(final_adapter),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("Training complete! Summary saved to", out / "train_summary.json")
    return summary

