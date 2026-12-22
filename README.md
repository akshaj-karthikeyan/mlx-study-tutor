# Local MLX AP & CS Study Tutor

A lightweight, 100% offline AI study tutor fine-tuned locally on Apple Silicon using Apple's **MLX** framework (`mlx-lm`) and **4-bit QLoRA**.

Built as a hands-on ML engineering side project to turn unstructured STEM class notes (AP Calculus BC, Precalculus, AP Physics 1, Python, and AP CSA Java) into structured Markdown flashcards and deliver **Socratic hints** that guide problem-solving without spoiling the final answer.

---

## Why I Built This
Off-the-shelf chat models usually blurt out the entire worked solution the moment you ask a homework or debugging question. I built this project to learn LLM fine-tuning under real consumer hardware constraints by training a compact local model to:
1. Convert raw class notes into consistent Markdown/LaTeX flashcards.
2. Respond to math, physics, and programming bugs with step-by-step guiding questions instead of giving away the final answer.
3. Train and run 100% offline on a **16 GB fanless MacBook Air** with minimal memory pressure.

---

## Hardware & Memory Engineering

Full 16-bit fine-tuning of a 4B parameter model requires ~64 GB of memory. To stay comfortably inside **16 GB of Apple Unified Memory** on a passively cooled laptop, this project freezes a 4-bit quantized base model and trains lightweight LoRA adapters on only **0.091% of total parameters (3.670M / 4,022.468M)**:

| Component / Parameter | Setting | Engineering Reason |
| :--- | :--- | :--- |
| **Machine** | 2026 MacBook Air (Apple Silicon M6, fanless) | Passive cooling requires compact, memory-safe runs |
| **Memory / OS** | 16 GB Unified Memory, macOS 27.3 | Shared CPU/GPU pool; kept peak usage at **4.290 GB** |
| **Base Model** | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Frozen 4-bit weights (~2.5 GB) retain STEM/coding knowledge |
| **Fine-Tuning Method** | QLoRA (`--num-layers 8`) | Trains low-rank adapter matrices on the top 8 transformer layers |
| **Batching** | `--batch-size 1`, `--grad-accumulation-steps 4` | Effective batch size of 4 at the memory cost of batch size 1 |
| **Memory Optimization** | `--grad-checkpoint`, `--max-seq-length 1024` | Cuts activation memory and prevents RAM spikes on long notes |
| **Schedule** | `--learning-rate 1e-5`, `--iters 150` | Conservative AdamW rate avoids forgetting base STEM knowledge |

---

## Training Results (150-Iteration QLoRA Run)

Training processed **56,137 tokens** across 150 iterations. Validation loss decreased monotonically on every evaluation checkpoint with **no overfitting**, dropping **67.3%** overall (`1.383` -> `0.452`) while peak unified memory stayed flat at **4.290 GB**.

| Iteration | Train Loss | Val Loss | Trained Tokens | Peak Unified Memory |
| :---: | :---: | :---: | :---: | :---: |
| **1** | — | 1.383 | — | — |
| **10** | 2.813 | — | 3,191 | 3.523 GB |
| **25** | — | 0.986 | — | — |
| **50** | 1.411 | 0.704 | 19,131 | 4.276 GB |
| **75** | — | 0.566 | — | — |
| **100** | 0.967 | 0.500 | 37,190 | 4.276 GB |
| **125** | — | 0.465 | — | — |
| **150** | **0.716** | **0.452** | **56,137** | **4.290 GB** |

### Key Metrics Summary
* **Trainable Parameters:** `0.091%` (3.670M / 4,022.468M)
* **Validation Loss Reduction:** `1.383` -> `0.452` (**-67.3%**)
* **Training Loss Reduction (Iter 10 -> 150):** `2.813` -> `0.716` (**-74.5%**)
* **Peak Unified Memory:** `4.290 GB` (under 27% of total 16 GB system memory)

---

## Project Structure

```text
study-tutor-mlx/
├── add_example.py       # Interactive CLI to append multi-line notes/code as valid JSONL
├── remove_example.py    # Numbered preview CLI to inspect and safely delete JSONL lines
├── prepare_dataset.py   # JSON schema & length validator + deterministic 80/10/10 splitter
├── raw_dataset.jsonl    # Master dataset (30 curated chat-format tutor examples)
├── data/
│   ├── train.jsonl      # 24 training examples (80%)
│   ├── valid.jsonl      # 3 validation examples (10%)
│   └── test.jsonl       # 3 held-out test examples (10%)
└── .gitignore           # Excludes .venv/, LoRA weights, and fused 4-bit model binaries
```

---

## Dataset Pipeline
Every example uses the `mlx-lm` chat JSONL schema anchored by a single consistent `system` prompt:
* **30 curated examples** spanning AP Calculus BC, Precalculus, AP Physics 1, Python, and AP CSA Java.
* **Data ingestion scripts (`add_example.py` & `remove_example.py`):** Allow pasting raw multi-line notes, code blocks, and LaTeX directly into Terminal while Python's `json.dumps()` handles escaping automatically.
* **Validation & splitting (`prepare_dataset.py`):** Checks JSON syntax, turn roles, system-prompt consistency, and character length before deterministically splitting (`seed=42`) into train, validation, and test files.

---

## Quick Start (Reproduce Locally)

```bash
# 1. Create and activate an isolated Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "mlx-lm[train]"

# 2. Validate and split the dataset (80% train / 10% valid / 10% test)
python3 prepare_dataset.py

# 3. Run 4-bit QLoRA fine-tuning
caffeinate -i mlx_lm.lora \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --train \
  --data ./data \
  --batch-size 1 \
  --grad-accumulation-steps 4 \
  --num-layers 8 \
  --max-seq-length 1024 \
  --grad-checkpoint \
  --learning-rate 1e-5 \
  --iters 150 \
  --steps-per-report 10 \
  --steps-per-eval 25 \
  --val-batches -1 \
  --save-every 50 \
  --adapter-path ./adapters

# 4. Permanently fuse the LoRA adapters into a standalone 4-bit model
mlx_lm.fuse \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path ./adapters \
  --save-path ./fused_tutor_4bit

# 5. Chat 100% offline
HF_HUB_OFFLINE=1 mlx_lm.chat \
  --model ./fused_tutor_4bit \
  --max-tokens 1024 \
  --system-prompt "You are a Personal Study & AP/CS Tutor. When given raw notes, convert them into clean, structured Markdown flashcards. When given a STEM or coding problem, use the Socratic method: guide the student step-by-step with targeted hints and never give away the final answer or complete fixed code immediately."
```

---

## Engineering Takeaways & Next Improvements
* **Memory efficiency on Apple Silicon:** Combining 4-bit quantization, gradient checkpointing, and batch accumulation kept peak RAM at **4.290 GB**—proving local LLM fine-tuning doesn't require cloud GPUs or 64 GB workstations.
* **Sequence-length truncation insight:** During training, `mlx-lm` flagged one long example at **1,161 tokens** (truncated to the 1,024-token cap). A clear next step is splitting denser multi-card note blocks into smaller chunks so zero tokens are clipped.
* **Future expansion:** Adding multi-turn Socratic follow-up dialogues (2–3 back-and-forth hints per problem) and benchmarking fused model outputs across more held-out AP free-response questions.
