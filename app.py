import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from backend import ask_rag, ask_image_rag, ask_audio_rag

load_dotenv()

st.set_page_config(
    page_title="Multimodal IT Troubleshooting",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ Multimodal IT Troubleshooting Assistant")
st.caption(
    "Ask questions from IT troubleshooting PDFs using text, screenshots, or voice."
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def save_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".bin"
    destination = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    destination.write_bytes(uploaded_file.getbuffer())
    return destination


def show_sources(result: dict):
    documents = result.get("documents", [])
    if not documents:
        st.info("No source passages were returned.")
        return
    with st.expander("View retrieved sources"):
        for number, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page", "unknown")
            modality = doc.metadata.get("modality", "text")
            source = doc.metadata.get("source", "PDF")
            st.markdown(f"**{number}. {source} — page {page} — {modality}**")
            st.write(doc.page_content[:1800])


def display_result(result: dict):
    if result.get("transcript"):
        st.markdown("**Audio transcription**")
        st.info(result["transcript"])
    if result.get("image_description"):
        st.markdown("**Screenshot analysis**")
        st.write(result["image_description"])
    st.markdown("### Troubleshooting response")
    st.markdown(result.get("answer", "No answer was returned."))
    show_sources(result)


with st.sidebar:
    st.header("Connection status")
    st.write("Groq API key:", "configured" if os.getenv("GROQ_API_KEY") else "missing")
    st.write(
        "Pinecone API key:",
        "configured" if os.getenv("PINECONE_API_KEY") else "missing",
    )
    st.divider()
    st.caption("Before asking questions, index your troubleshooting PDF with ingest.py.")

tab_text, tab_image, tab_audio = st.tabs([
    "💬 Ask a question", "🖼️ Upload screenshot", "🎙️ Upload voice recording"
])

with tab_text:
    st.subheader("Text-based troubleshooting")
    question = st.text_area(
        "Describe your IT issue",
        placeholder="Example: I cannot log in to my laptop. It says incorrect credentials.",
        height=110,
        key="text_question",
    )
    if st.button("Find solution", type="primary", key="ask_text"):
        if not question.strip():
            st.warning("Please enter your IT issue.")
        else:
            with st.spinner("Searching the troubleshooting knowledge base..."):
                try:
                    result = ask_rag(question)
                    display_result(result)
                except Exception as exc:
                    st.error(f"Could not complete the request: {exc}")

with tab_image:
    st.subheader("Screenshot-based troubleshooting")
    uploaded_image = st.file_uploader(
        "Upload an error screenshot",
        type=["png", "jpg", "jpeg", "webp"],
        key="image_upload",
    )
    image_question = st.text_input(
        "What would you like to know?",
        value="How can I resolve this IT issue?",
        key="image_question",
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded screenshot", use_container_width=True)
    if st.button("Analyze screenshot", type="primary", key="ask_image"):
        if uploaded_image is None:
            st.warning("Please upload a screenshot first.")
        else:
            with st.spinner("Analyzing screenshot and searching the PDF knowledge base..."):
                try:
                    image_path = save_upload(uploaded_image)
                    result = ask_image_rag(image_path, image_question)
                    display_result(result)
                except Exception as exc:
                    st.error(f"Could not analyze the screenshot: {exc}")

with tab_audio:
    st.subheader("Voice-based troubleshooting")
    uploaded_audio = st.file_uploader(
        "Upload an audio recording",
        type=["mp3", "wav", "m4a", "ogg", "flac", "mp4", "webm"],
        key="audio_upload",
    )
    if uploaded_audio:
        st.audio(uploaded_audio)
    if st.button("Transcribe and troubleshoot", type="primary", key="ask_audio"):
        if uploaded_audio is None:
            st.warning("Please upload an audio recording first.")
        else:
            with st.spinner("Transcribing audio and searching the knowledge base..."):
                try:
                    audio_path = save_upload(uploaded_audio)
                    result = ask_audio_rag(audio_path)
                    display_result(result)
                except Exception as exc:
                    st.error(f"Could not process the audio: {exc}")

st.divider()
st.caption(
    "This version retrieves guidance from your indexed IT troubleshooting PDF. "
    "It does not execute fixes on the employee's device."
)
