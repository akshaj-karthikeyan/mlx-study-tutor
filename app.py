import os
import re
import streamlit as st

os.environ["HF_HUB_OFFLINE"] = "1"

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL_PATH = "./fused_tutor_4bit"
SYSTEM_PROMPT = (
    "You are a Personal Study & AP/CS Tutor. When given raw notes, convert them "
    "into clean, structured Markdown flashcards. When given a STEM or coding "
    "problem, use the Socratic method: guide the student step-by-step with "
    "targeted hints and never give away the final answer or complete fixed code immediately."
)

st.set_page_config(page_title="Local MLX Study Tutor", page_icon="📚")
st.title("📚 Local MLX AP/CS Study Tutor")
st.caption("Running 100% offline on Apple Silicon")


def fix_latex(text: str) -> str:
    """Normalize LaTeX delimiters and trim spaces inside $ ... $ so Streamlit renders every equation."""
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\$)\$\s+([^\$\n]+?)\s+\$(?!\$)", r"$\1$", text)
    return text


@st.cache_resource
def load_tutor():
    return load(MODEL_PATH)


with st.sidebar:
    if st.button("Reset Conversation"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

model, tokenizer = load_tutor()
sampler = make_sampler(temp=0.3)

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
