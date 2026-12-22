<img width="1338" height="3002" alt="demo" src="https://github.com/user-attachments/assets/e3ddc588-cd7c-4359-9d1e-96036df4e623" />


A lightweight, 100% offline AI study tutor fine-tuned locally on Apple Silicon using Apple's **MLX** framework (`mlx-lm`) and **4-bit QLoRA**, served through a local **Streamlit** chat interface with live Markdown and LaTeX math rendering.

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
├── app.py               # Offline Streamlit chat UI with live LaTeX & Markdown rendering
├── requirements.txt     # Python dependencies (mlx-lm[train], streamlit)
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

## Requirements
* **Hardware:** Apple Silicon Mac (M1 / M2 / M3 / M4 / M5 / M6) with **16 GB+ Unified Memory** recommended
* **Software:** macOS + Python 3.10+ (installs everything inside an isolated `.venv` — nothing permanent)

## Try It Yourself (3 Commands)

```bash
# 1. Clone the repository
git clone [https://github.com/akshaj-karthikeyan/mlx-study-tutor.git](https://github.com/akshaj-karthikeyan/mlx-study-tutor.git)
cd mlx-study-tutor

# 2. Set up the isolated environment and launch the chat UI
bash setup.sh

# 3. (Optional, ~5-10 min) Fine-tune & fuse your own Socratic tutor locally
bash train.sh
```

> **Skip Training (Fastest Option):** Want to try my exact 150-step fine-tuned tutor immediately without waiting ~5–10 minutes for `bash train.sh`? Download `tutor-lora-adapter.zip` from the [**v1.0 Release**](https://github.com/akshaj-karthikeyan/mlx-study-tutor/releases/latest), unzip it into an `adapters/` folder inside the project directory, and run `bash setup.sh` — `app.py` will automatically detect and load the trained LoRA adapters.

---

## Engineering Takeaways & Next Improvements
* **Memory efficiency on Apple Silicon:** Combining 4-bit quantization, gradient checkpointing, and batch accumulation kept peak RAM at **4.290 GB**—proving local LLM fine-tuning doesn't require cloud GPUs or 64 GB workstations.
* **LaTeX post-processing for local UI:** Added regex normalization in `app.py` to convert `[ ... ]` / `\(...\)` delimiters and trim whitespace inside `$...$` blocks so equations render cleanly in Streamlit.
* **Sequence-length truncation insight:** During training, `mlx-lm` flagged one long example at **1,161 tokens** (truncated to the 1,024-token cap). A clear next step is splitting denser multi-card note blocks into smaller chunks so zero tokens are clipped.
