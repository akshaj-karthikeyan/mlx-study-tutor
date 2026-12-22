import os
import re
from pathlib import Path
import streamlit as st

FUSED_DIR = Path("./fused_tutor_4bit")
ADAPTER_DIR = Path("./adapters")
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

# Stay strictly offline when the local fused model is present
if FUSED_DIR.exists():
    os.environ["HF_HUB_OFFLINE"] = "1"

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

SYSTEM_PROMPT = (
    "You are a Personal Study & AP/CS Tutor. When given raw notes, convert them "
    "into clean, structured Markdown flashcards. When given a STEM or coding "
    "problem, use the Socratic method: guide the student step-by-step with "
    "targeted hints and never give away the final answer or complete fixed code immediately."
)

st.set_page_config(page_title="Local MLX Study Tutor", page_icon="📚")
st.title("📚 Local MLX AP/CS Study Tutor")
st.caption("Running locally on Apple Silicon via MLX")


def fix_latex(text: str) -> str:
    """Normalize LaTeX delimiters and trim spaces inside $ ... $ so Streamlit renders every equation."""
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\$)\$\s+([^\$\n]+?)\s+\$(?!\$)", r"$\1$", text)
    return text


@st.cache_resource
def load_tutor():
    if FUSED_DIR.exists():
        model, tokenizer = load(str(FUSED_DIR))
        return model, tokenizer, "Fused Fine-Tuned Tutor (Offline)"
    if (ADAPTER_DIR / "adapters.safetensors").exists():
        model, tokenizer = load(BASE_MODEL, adapter_path=str(ADAPTER_DIR))
        return model, tokenizer, "Base Model + LoRA Adapters"
    model, tokenizer = load(BASE_MODEL)
    return model, tokenizer, "Base Model (Untrained Fallback)"


model, tokenizer, mode_label = load_tutor()
sampler = make_sampler(temp=0.3)

with st.sidebar:
    st.markdown(f"**Active Model:** `{mode_label}`")
    if "Fallback" in mode_label:
        st.info("Tip: Run `bash train.sh` in Terminal to fine-tune and fuse your own Socratic tutor.")
    if st.button("Reset Conversation"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(fix_latex(msg["content"]))

if user_input := st.chat_input("Paste messy class notes or ask an AP/CS question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    prompt = tokenizer.apply_chat_template(
        st.session_state.messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""
        for chunk in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=1024,
            sampler=sampler,
        ):
            full_reply += chunk.text
            placeholder.markdown(fix_latex(full_reply) + "▌")
        placeholder.markdown(fix_latex(full_reply))

    st.session_state.messages.append({"role": "assistant", "content": full_reply})
