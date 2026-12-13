import base64
import io
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from PIL import Image
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
TEXT_MODEL = os.getenv("TEXT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME", "it-troubleshoot-multimodal-rag"
).lower()
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "fy2026-demo")
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", "data/extracted_images"))
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

_embeddings = None
_vectorstore = None
_retriever = None
_text_llm = None
_groq_client = None


def _check_keys() -> None:
    missing = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not PINECONE_API_KEY:
        missing.append("PINECONE_API_KEY")
    if missing:
        raise RuntimeError(
            "Missing API key(s) in .env: " + ", ".join(missing)
        )


def get_groq_client() -> Groq:
    global _groq_client
    _check_keys()
    if _groq_client is None:
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def get_vectorstore() -> PineconeVectorStore:
    """Connect to the Pinecone index used by the notebook project."""
    global _embeddings, _vectorstore
    _check_keys()
    if _vectorstore is not None:
        return _vectorstore

    _embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    dimension = len(_embeddings.embed_query("embedding dimension check"))

    pc = Pinecone(api_key=PINECONE_API_KEY)
    if not pc.has_index(PINECONE_INDEX_NAME):
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=os.getenv(
                "PINECONE_REGION", "us-east-1"
            )),
        )
        # Wait until Pinecone reports the index ready.
        import time
        for _ in range(60):
            if pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
                break
            time.sleep(2)
        else:
            raise TimeoutError("Pinecone index did not become ready in time.")

    description = pc.describe_index(PINECONE_INDEX_NAME)
    actual_dimension = description.dimension
    if actual_dimension != dimension:
        raise ValueError(
            f"Pinecone index '{PINECONE_INDEX_NAME}' has dimension "
            f"{actual_dimension}, but {EMBEDDING_MODEL} produces {dimension}. "
            "Use an index with the matching dimension or update the embedding model."
        )

    _vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=_embeddings,
        namespace=PINECONE_NAMESPACE,
    )
    return _vectorstore


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = get_vectorstore().as_retriever(
            search_kwargs={"k": int(os.getenv("RETRIEVAL_K", "5"))}
        )
    return _retriever


def get_text_llm():
    global _text_llm
    _check_keys()
    if _text_llm is None:
        _text_llm = ChatGroq(
            model=TEXT_MODEL,
            api_key=GROQ_API_KEY,
            temperature=0,
        )
    return _text_llm


def format_context(documents: list[Document]) -> str:
    sections = []
    for doc in documents:
        page = doc.metadata.get("page", "unknown")
        modality = doc.metadata.get("modality", "text")
        sections.append(
            f"[Page {page} | {str(modality).upper()}]\n{doc.page_content}"
        )
    return "\n\n".join(sections)


def image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_uploaded_image(image_path: str | Path) -> str:
    """Describe an employee's screenshot before searching the IT knowledge base."""
    prompt = (
        "You are an IT support screenshot analyst. Describe the visible error "
        "message, application, operating-system elements, and any useful clues. "
        "Quote exact error text when legible. Do not invent details. "
        "Do not claim that a fix has been performed."
    )
    response = get_groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": image_to_data_url(image_path)
                }},
            ],
        }],
        temperature=0,
        max_completion_tokens=600,
    )
    return response.choices[0].message.content.strip()


def answer_with_vision(
    question: str,
    context: str,
    image_paths: list[str | Path],
) -> str:
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": f"""
You are an IT troubleshooting assistant.
Use only the retrieved report context and the attached images.
If the report does not contain the answer, clearly say:
"I could not find that information in the report."
Give safe, ordered troubleshooting steps. Do not claim a step was executed.
Mention page numbers when available.

Retrieved context:
{context}

User question:
{question}
""",
    }]
    for path in image_paths[:3]:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(path)},
        })

    response = get_groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_completion_tokens=700,
    )
    return response.choices[0].message.content.strip()


def _existing_visual_paths(documents: list[Document]) -> list[str]:
    paths = []
    for doc in documents:
        if doc.metadata.get("modality") == "visual":
            stored_path = doc.metadata.get("image_path")
            if stored_path and Path(stored_path).exists():
                paths.append(str(stored_path))
    return paths


def ask_rag(question: str) -> dict:
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    documents = get_retriever().invoke(question.strip())
    if not documents:
        return {
            "answer": "I could not find that information in the report.",
            "documents": [],
            "image_paths": [],
        }

    context = format_context(documents)
    image_paths = _existing_visual_paths(documents)

    if image_paths:
        answer = answer_with_vision(question, context, image_paths)
    else:
        prompt = ChatPromptTemplate.from_template("""
You are a helpful IT troubleshooting assistant.
Use only the retrieved context below.
If the answer is not available, say:
"I could not find that information in the report."
Give safe, numbered steps and mention page numbers where possible.

Context:
{context}

Question:
{question}

Answer:
""")
        chain = prompt | get_text_llm() | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

    return {
        "answer": answer,
        "documents": documents,
        "image_paths": image_paths,
    }


def ask_image_rag(image_path: str | Path, question: str) -> dict:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Screenshot not found: {path}")

    image_description = analyze_uploaded_image(path)
    retrieval_query = (
        f"{question.strip()}\nScreenshot information: {image_description}"
        if question and question.strip()
        else image_description
    )
    documents = get_retriever().invoke(retrieval_query)
    context = format_context(documents)
    image_paths = [str(path)] + [
        p for p in _existing_visual_paths(documents) if p != str(path)
    ]
    answer = answer_with_vision(
        question=(
            f"{question or 'Analyze and troubleshoot this screenshot.'}\n\n"
            f"Screenshot analysis:\n{image_description}"
        ),
        context=context,
        image_paths=image_paths[:3],
    )
    return {
        "image_description": image_description,
        "answer": answer,
        "documents": documents,
        "image_paths": image_paths[:3],
    }


def transcribe_audio(audio_path: str | Path) -> str:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    with path.open("rb") as audio_file:
        result = get_groq_client().audio.transcriptions.create(
            file=(path.name, audio_file.read()),
            model=WHISPER_MODEL,
            response_format="text",
        )
    return str(result).strip()


def ask_audio_rag(audio_path: str | Path) -> dict:
    transcript = transcribe_audio(audio_path)
    result = ask_rag(transcript)
    result["transcript"] = transcript
    return result
