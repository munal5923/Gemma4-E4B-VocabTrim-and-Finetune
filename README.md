# Gemma-4-E4B Hausa–English Vocabulary Trimming & Clinical Fine-Tuning

End-to-end research and engineering pipeline to compress **`google/gemma-4-E4B-it`** (**14.89 GiB → 8.59 GiB BF16 → 2.62 GB INT4 LiteRT-LM**, **−82.4%**) for offline Hausa–English primary health care support (Nigerian CHEWs/JCHEWs), without layer pruning or zero-shot accuracy loss.

**Published Artifacts on Hugging Face:**
- **Merged BF16 Model:** [`munahl/gemma-4-E4B-it-hau-en-48k-chew-sft-bf16`](https://huggingface.co/munahl/gemma-4-E4B-it-hau-en-48k-chew-sft-bf16)
- **Trimmed 48K Base:** [`munahl/gemma-4-E4B-it-hau-en-48k-textonly-bf16`](https://huggingface.co/munahl/gemma-4-E4B-it-hau-en-48k-textonly-bf16)
- **Mobile/Edge INT4 Package (`.litertlm`):** [`munahl/gemma-4-E4B-it-hau-en-48k-chew-sft-litertlm`](https://huggingface.co/munahl/gemma-4-E4B-it-hau-en-48k-chew-sft-litertlm)

> **Clinical Safety Notice:** Intended strictly as an offline decision-support and patient-counseling aid for **trained primary health workers (human-in-the-loop)**. Not a substitute for clinical judgment, national standing orders, or emergency hospital referral.

---

## 1. Key Architectural Insight & Vocabulary Trimming

Auditing `google/gemma-4-E4B-it`'s safetensors headers revealed that **43.6% of total parameters (3.49B / 6.50 GiB BF16)** lived in just two 262,144-row vocabulary tables—`embed_tokens` (`[262144, 2560]`, 1.25 GiB) and Per-Layer Embeddings `embed_tokens_per_layer` (`[262144, 10752]`, 5.25 GiB)—alongside 5.98% in `vision_tower` and `audio_tower`.

In [`colab/vocab_research.ipynb`](colab/vocab_research.ipynb):
1. **Frequency + Clinical-Seed BPE Pruning:** Pruned the 262K vocab to 64K / **48K** / 32K while force-pinning **1,644 seed tokens** (control/turn markers + **608 Hausa/English clinical terms & mobile spellings**, preserving hooked orthography `ɓ, ɗ, ƙ, ƴ`) and 114,393 consistent BPE merges for 48K.
2. **Zero Fertility Regression:** Clinical Hausa token fertility remained identical between 262K and 48K (`1.667` standard Hausa, `1.458` noisy mobile Hausa, `1.640` code-switched; `0.022%` Belebele byte fallback).
3. **Tensor Slicing & Modality Stripping:** Sliced both BF16 embedding/PLE tables (`262144 → 48000`), recursively remapped `*_token_id` configs, dropped vision/audio towers, and flattened into standalone `Gemma4ForCausalLM` (**7.996B → 4.612B params**, **14.89 → 8.59 GiB BF16**, **−42.3%**).

---

## 2. WHO Clinical Data Extraction Pipeline (`src/`)

Built a reproducible clinical + general Hausa data pipeline grounded in 6 WHO primary-care manuals (IMCI Chart Booklet, Maternal Health, Hospital Care for Children, Malaria Guidelines [pages 102–229], WHO PEN, PHC Low-Resource Guidelines):

- **Pre-Filtering & Chunking (`src/s1_ingest_chunk.py`):** Heuristic filtering strips non-clinical pages (GRADE tables, references, TOC, surgical/ICU), audits cross-PDF overlap via MinHash, and segments text into structure-aware chunks.
- **3-Model Teacher Bake-Off (`src/s2_bakeoff.py`):** Benchmarked `gemini-4-neon`, `gemini-4-hydrogen`, and `gemini-3.8-flash` on stratified control chunks; `gemini-4-hydrogen` (`LOW` thinking) delivered 100% Hausa hooks, 100% inline glossing, and clean weak-chunk rejection.
- **Flexible 0–5 Multi-Pass Generation (`src/s3_build_batches.py`, `src/s4_run_batches.py`, `src/s6_general_hausa.py`):** Multi-pass clinical Batch generation (feeding `already_covered` summaries to prevent duplicates and skipping low-signal chunks cleanly) alongside non-health Hausa conversations, enforcing single/multi-turn workflows, inline plain-Hausa clinical glossing, and banned-calque rules.
- **Mobile-Noise Augmentation & QA (`src/s5_noisy.py`, `src/s7_qa_filter.py`, `src/s8_merge_split.py`):** Applied realistic Nigerian phone-typing shortcuts (`ɓ→b`, `ɗ→d`, `ƙ→k`, merged spoken words) to user turns only (assistant turns verified byte-identical), followed by automated QA, MinHash deduplication, zero-leakage checks against frozen `HEALTH_BENCH_50`, and a 95/5 train/val split grouped by `section_id`.

---

## 3. BF16 LoRA Fine-Tuning & Edge Export (`phase4_modal/`)

Because the trimmed checkpoint is only 8.59 GiB, we trained **full 16-bit BF16 LoRA** (`r=32`, `lora_alpha=64`, `lr=8e-5`, cosine schedule, 2 epochs) on a Modal `A100-80GB` (`phase4_modal/modal_app.py`), avoiding 4-bit QLoRA quantization noise before edge export:

- **Deterministic Loss Masking (`phase4_modal/src/formatting.py`):** Local CPU unit testing (`phase4_modal/tests/test_loss_masking.py`) caught missing `{% generation %}` Jinja tags in Gemma 4's chat template; masked explicitly on `<|turn>model\n` … `<turn|>` token IDs (`enable_thinking=False`) so 100% of system/user tokens stay `-100`.
- **Clean BF16 Merge & LiteRT-LM PTQ (`phase4_modal/src/merge_and_export.py`):** Merged in BF16 and exported via `litert-torch export_hf --externalize_embedder` to **`model.litertlm` (2,615.3 MB / 2.62 GB INT4)**.

---

## 4. Benchmarks & Key Results

### Accuracy, Compression & Health Triage Parity

| Checkpoint | Vocab | Size | AfriMMLU-hau (500) | Belebele-hau (900) | Val Loss | `HEALTH_BENCH_50` Avg Words | Red-Flag Urgency | Hausa Hooks (`ɓɗƙƴ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrimmed `gemma-4-E4B-it` | 262,144 | 14.89 GiB | 39.20% | 52.33% | — | — | — | — |
| Trimmed 48K Base (Zero-Shot) | 48,000 | 8.59 GiB | **40.00%** | 52.78% | 2.8409 | 156.9 | 21 / 25 | 44 / 47 |
| **Trimmed 48K SFT (Merged BF16)** | **48,000** | **8.59 GiB** | 38.60% | **55.33%** | **1.2119** | **72.4** | **22 / 25** | 45 / 47 |

---

## 5. Repository Structure

```text
├── colab/
│   └── vocab_research.ipynb        # Phase 1–3 safetensors audit, BPE pruning & embedding slicing
├── config/
│   ├── pipeline_config.yaml        # Batch quotas, budget caps & model settings
│   ├── system_prompts.yaml         # Locked CHEW system prompt & teacher/QA prompts
│   ├── hausa_clinical_glossary.json# Approved Hausa medical terms, glosses & banned calques
│   ├── few_shot_examples.json      # IMCI 2014 gold-standard examples
│   └── tokenizer_48k/              # Trimmed 48K Hausa–English tokenizer & Gemma 4 chat template
├── data/
│   ├── eval_sets/                  # Frozen AfriMMLU-hau, Belebele-hau & HEALTH_BENCH_50
│   └── results/                    # Phase 1 baseline metrics & review CSVs
├── src/                            # Phase 2b data pipeline (s0_probe_api -> s8_merge_split)
├── phase4_modal/                   # Modal BF16 LoRA training, eval_bench, eval_mcq & LiteRT export
│   ├── modal_app.py
│   ├── config/train_config.yaml
│   ├── src/
│   └── tests/test_loss_masking.py
└── tests/                          # Schema, filter, cost & grouped-split unit tests
```

---

## 6. Quickstart

### Local Setup & Unit Tests
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install google-genai pymupdf pydantic datasketch pandas pyyaml python-dotenv tenacity pytest transformers huggingface_hub modal
pytest -q
```

### Data Pipeline (`src/`)
Configure `GEMINI_API_KEY` in `.env`, place WHO PDFs in `data/raw_pdfs/`, and run:
```bash
python src/s1_ingest_chunk.py
python src/s3_build_batches.py --pass 1
python src/s4_run_batches.py --submit data/04_batch/requests/pass1_gemini-4-hydrogen_LOW.jsonl --confirm-submit
python src/s4_run_batches.py --download
python src/s5_noisy.py && python src/s7_qa_filter.py && python src/s8_merge_split.py
```

### Modal BF16 LoRA Fine-Tuning & LiteRT-LM Export (`phase4_modal/`)
```bash
modal setup
modal secret create huggingface-secret HF_TOKEN=hf_...

modal run phase4_modal/modal_app.py::upload_data
modal run --detach phase4_modal/modal_app.py::train
modal run phase4_modal/modal_app.py::eval_bench --checkpoint final_adapter
modal run phase4_modal/modal_app.py::eval_mcq
modal run --detach phase4_modal/modal_app.py::merge_and_push --checkpoint final_adapter --push
modal run --detach phase4_modal/modal_app.py::export_litert
```

---

## License & Attribution

- See `LICENSE` in this repository.
- Base model weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms); WHO-derived clinical training artifacts follow [CC BY-NC-SA 3.0 IGO](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/) (non-commercial, share-alike).
