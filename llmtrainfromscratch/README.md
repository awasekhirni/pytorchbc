# LLM Training & Post-Training Pipeline — PyTorch Learning Modules

1. Collect & Process data 
  - collect data, preprocess, tokenizee 
2. Build your model 
  - frameworks (pytorch, tensorflow) - this repo is for pytorch, there is another repo for tensorflow, libraries  suchas hugging face and langchain
3. setup your environment 
 - python 3.10+, gpu support, cloud, on prem
4. train & test your model 
  - parameter setting, optimization with Adam/AdamW/SGD, testing 7 reviewing results
5.modify parameters
  - hyperparameter tuning 9learning rate, batch size, epochs 

A bundle of **16 self-contained PyTorch learning modules**, one per "card" of an
end-to-end Large Language Model (LLM) training & post-training pipeline
(pretraining → post-training → evaluation → deployment). Each file is an
independent, runnable lesson: it builds the concept from scratch in PyTorch,
runs on synthetic data, prints expected-vs-actual outcomes, and saves a figure.

I need to think of adding more examples for various datasets 
- Existing Public datassets 
  - https://www.commoncrawl.org/overview
  - https://pile.eleuther.ai/
  - star coder https://arxiv.org/pdf/2305.06161
  - hugging face https://huggingface.co/datasets
  - private datasets - 
  - tinystories dataset -https://huggingface.co/datasets/roneneldan/TinyStories


Todo
- Training a causal language model from scratch (16 llm ops pipeline like this )

## Requirements

- Python 3.10+
- PyTorch (CPU build is fine — tested with `torch 2.15.0+cpu`)
- numpy, matplotlib

Install:
```bash
pip install torch numpy matplotlib
# or, for a CPU-only torch:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

See `requirements.txt`.

## How to run

Every file is standalone — run any one directly:
```bash
python card_03_pretraining_causal_lm.py
```
Each module calls `set_seed(42)` → `run_tests()` (asserts) → `demo()` (narrated
end-to-end run) → saves a PNG to `figures/`. Exit code 0 means all asserts
passed. Run the whole bundle:
```bash
for f in card_*.py; do echo "== $f =="; python "$f" | tail -3; done
```

## The 16 cards

| # | File | Concept |
|---|------|---------|
| 1 | `card_01_data_preparation_tokenization.py` | Data prep, BPE tokenization, HDF5/JSONL schemas, provenance, PII scrub, dedup |
| 2 | `card_02_transformer_architecture.py` | Decoder-only Transformer from primitives (RMSNorm, RoPE, MHA/GQA, SwiGLU, MoE) |
| 3 | `card_03_pretraining_causal_lm.py` | Causal-LM pretraining loop (packing, AdamW, warmup+cosine LR, grad-accum, ckpt) |
| 4 | `card_04_text_generation_inference.py` | Generation with KV-cache, greedy/temp/top-k/top-p, repetition penalty, TTFT |
| 5 | `card_05_sft_instruction_tuning.py` | Supervised fine-tuning with prompt-loss masking + LoRA + forgetting canary |
| 6 | `card_06_rft_star.py` | Rejection-sampling FT / STaR self-training with a verifier |
| 7 | `card_07_reward_modeling_orm_prm.py` | ORM (Bradley-Terry) & PRM (step-level) reward models |
| 8 | `card_08_preference_optimization_dpo.py` | DPO, ORPO, KTO, SimPO compared side by side |
| 9 | `card_09_iterative_online_dpo.py` | Online/iterative DPO: rollout → label → DPO update |
| 10 | `card_10_ppo.py` | PPO for RLHF: rollouts, GAE, clipped objective, KL penalty |
| 11 | `card_11_grpo.py` | GRPO group-relative advantages; compared with RLOO & ReMax |
| 12 | `card_12_dapo.py` | DAPO: decoupled clip, dynamic sampling, token-level loss for long-CoT |
| 13 | `card_13_rlvr.py` | RL with Verifiable Rewards (deterministic verifiers, transfer boundary) |
| 14 | `card_14_safety_unlearning.py` | Safety SFT + machine unlearning (TOFU-style forget/retain) |
| 15 | `card_15_evaluation_benchmarking.py` | Perplexity, exact-match, BLEU, ROUGE-L, judge stub, promotion gate |
| 16 | `card_16_chat_deployment.py` | Chat template, KV prefix cache, simulated continuous batching, SLO canary |

## Design notes

- **Self-contained**: no HuggingFace / TRL / datasets / vLLM / network. Every
  model, tokenizer, and dataset is built from scratch with `torch`+`numpy`.
- **DRY + dataclasses**: each module uses `@dataclass` configs and shared
  helpers defined once at the top of the file.
- **Educational, toy-sized**: tiny Transformers (2 layers, d_model≈64,
  char/byte vocab) so each file runs on CPU in well under 60 s.
- **Synthetic data**: every dataset is generated in-code with a fixed seed
  (reproducible). Real datasets named in each card (The Pile, Alpaca, HH-RLHF,
  GSM8K, etc.) are referenced for context only.
- **Edge cases & tests**: each file has `test_edge_cases()` (empty/wrong-type/
  extreme inputs) and `run_tests()` (asserts on shapes, finiteness, loss
  decrease, invariants) that print `[PASS]` lines.
- **Figures**: each module saves one PNG to `figures/` (loss curves, metric
  bars, attention masks, throughput, etc.).

## Caveats

- These are **teaching implementations**, not production code. Real training
  uses bf16/FP8, FSDP/TP/PP, vLLM rollouts, etc. — noted in each module's
  docstring.
- Some asserted "improvement" metrics use tolerances because the toy models are
  tiny and stochastic; tolerances are documented in each file.
- Tested on `torch 2.15.0+cpu`, Python 3.12, numpy 2.1, matplotlib 3.9.
