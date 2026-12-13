import base64
import hashlib
import io
import os
import re
import time
from pathlib import Path
from typing import Any

import fitz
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

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "data" / "extracted_images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
INDEX_NAME_RAW = os.getenv("PINECONE_INDEX_NAME", "ITTroubleshoot-multimodal-rag")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "fy2026-demo")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

_groq_client = None
_text_llm = None
_embeddings = None
_vectorstore = None
_retriever = None
_pinecone_index_name = None


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is missing. Add it to the .env file in the project folder."
        )
    return value


def groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=_required_env("GROQ_API_KEY"))
    return _groq_client


def text_llm() -> ChatGroq:
    global _text_llm
    if _text_llm is None:
        _text_llm = ChatGroq(
            model=TEXT_MODEL,
            api_key=_required_env("GROQ_API_KEY"),
            temperature=0,
        )
    return _text_llm


def embeddings_model() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def normalize_index_name(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    if not normalized:
        raise ValueError("PINECONE_INDEX_NAME must contain letters or numbers.")
    return normalized[:45].rstrip("-")


def get_vectorstore() -> PineconeVectorStore:
    """Connect to the configured Pinecone index; create it with the real embedding dimension."""
    global _vectorstore, _pinecone_index_name
    if _vectorstore is not None:
        return _vectorstore

    api_key = _required_env("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    index_name = normalize_index_name(INDEX_NAME_RAW)
    dimension = len(embeddings_model().embed_query("dimension check"))

    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        # Wait until Pinecone reports that the index is ready.
        for _ in range(60):
            description = pc.describe_index(index_name)
            if description.status["ready"]:
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"Pinecone index {index_name} did not become ready.")

    description = pc.describe_index(index_name)
    actual_dimension = description.dimension
    if actual_dimension != dimension:
        raise ValueError(
            f"Pinecone index '{index_name}' has dimension {actual_dimension}, "
            f"but {EMBEDDING_MODEL} produces {dimension}. Use a new index name "
            "or recreate the index with the correct dimension."
        )

    os.environ["PINECONE_API_KEY"] = api_key
    _pinecone_index_name = index_name
    _vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings_model(),
        namespace=NAMESPACE,
    )
    return _vectorstore


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = get_vectorstore().as_retriever(search_kwargs={"k": 5})
    return _retriever


def image_to_data_url(image_path: str | Path) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_uploaded_image(image_path: str | Path) -> str:
    prompt = (
        "You are an IT support screenshot analyst. Describe visible error messages, "
        "error codes, application names, buttons, and relevant UI state. "
        "Do not guess hidden causes. If text is unclear, say so."
    )
    response = groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
            ],
        }],
        temperature=0,
        max_completion_tokens=600,
    )
    return (response.choices[0].message.content or "").strip()


def summarize_visual(image_path: str | Path, page_number: int) -> str:
    prompt = (
        f"This visual was extracted from page {page_number} of an IT troubleshooting "
        "reference PDF. Describe useful factual information. For diagrams, explain "
        "components and flow. For charts, mention visible values and trends. "
        "Do not invent information."
    )
    response = groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
            ],
        }],
        temperature=0,
        max_completion_tokens=500,
    )
    return (response.choices[0].message.content or "").strip()


def extract_multimodal_documents(pdf_path: str | Path) -> list[Document]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents: list[Document] = []
    seen_xrefs: set[int] = set()
    pdf = fitz.open(str(pdf_path))
    try:
        for page_index, page in enumerate(pdf):
            page_number = page_index + 1
            text = page.get_text("text").strip()
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "page": page_number,
                        "modality": "text",
                        "source": pdf_path.name,
                    },
                ))

            # PyMuPDF table extraction is available in recent PyMuPDF versions.
            try:
                for table_number, table in enumerate(page.find_tables().tables, start=1):
                    dataframe = table.to_pandas()
                    if not dataframe.empty:
                        documents.append(Document(
                            page_content=dataframe.to_markdown(index=False),
                            metadata={
                                "page": page_number,
                                "modality": "table",
                                "table_number": table_number,
                                "source": pdf_path.name,
                            },
                        ))
            except Exception as exc:
                print(f"Table extraction warning on page {page_number}: {exc}")

            for image_number, image_info in enumerate(page.get_images(full=True), start=1):
                xref = image_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                image_data = pdf.extract_image(xref)
                extension = image_data.get("ext", "png")
                image_path = IMAGE_DIR / (
                    f"{pdf_path.stem}_page_{page_number}_image_{image_number}.{extension}"
                )
                image_path.write_bytes(image_data["image"])
                try:
                    summary = summarize_visual(image_path, page_number)
                    if summary:
                        documents.append(Document(
                            page_content=summary,
                            metadata={
                                "page": page_number,
                                "modality": "visual",
                                "image_path": str(image_path.resolve()),
                                "source": pdf_path.name,
                            },
                        ))
                except Exception as exc:
                    print(f"Vision summary warning on page {page_number}: {exc}")
    finally:
        pdf.close()

    if not documents:
        raise ValueError("No text, tables, or embedded images could be extracted from this PDF.")
    return documents


def _stable_document_id(doc: Document) -> str:
    identity = (
        f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|"
        f"{doc.metadata.get('modality')}|{doc.metadata.get('table_number', '')}|"
        f"{doc.page_content}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def index_pdf(pdf_path: str | Path) -> dict[str, Any]:
    docs = extract_multimodal_documents(pdf_path)
    ids = [_stable_document_id(doc) for doc in docs]
    get_vectorstore().add_documents(documents=docs, ids=ids)
    return {
        "document_count": len(docs),
        "text_count": sum(d.metadata.get("modality") == "text" for d in docs),
        "table_count": sum(d.metadata.get("modality") == "table" for d in docs),
        "visual_count": sum(d.metadata.get("modality") == "visual" for d in docs),
        "source": Path(pdf_path).name,
    }


def format_context(documents: list[Document]) -> str:
    parts = []
    for doc in documents:
        page = doc.metadata.get("page", "?")
        modality = str(doc.metadata.get("modality", "unknown")).upper()
        parts.append(f"[Page {page} | {modality}]\n{doc.page_content}")
    return "\n\n".join(parts)


def answer_with_vision(question: str, context: str, image_paths: list[str]) -> str:
    content = [{
        "type": "text",
        "text": (
            "You are an IT troubleshooting assistant. Use only the retrieved context "
            "and attached visuals. Explain relevant steps clearly. Mention source page "
            "numbers where available. If the answer is absent, say: "
            "'I could not find that information in the report.'\n\n"
            f"Context:\n{context}\n\nQuestion:\n{question}"
        ),
    }]
    for image_path in image_paths[:3]:
        if Path(image_path).exists():
            content.append({
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image_path)},
            })
    response = groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_completion_tokens=700,
    )
    return (response.choices[0].message.content or "").strip()


def _generate_text_answer(question: str, context: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful IT troubleshooting assistant.
Use only the retrieved context below. Do not invent steps, commands, or causes.
If the answer is not available in the context, say:
"I could not find that information in the report."
Mention page numbers when possible.

Context:
{context}

Question:
{question}

Answer:"""
    )
    chain = prompt | text_llm() | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


def ask_rag(question: str) -> dict[str, Any]:
    if not question or not question.strip():
        raise ValueError("Enter a question before submitting.")
    retrieved_docs = get_retriever().invoke(question.strip())
    if not retrieved_docs:
        return {"answer": "I could not find that information in the report.", "documents": []}

    context = format_context(retrieved_docs)
    image_paths = []
    for doc in retrieved_docs:
        path = doc.metadata.get("image_path")
        if doc.metadata.get("modality") == "visual" and path and Path(path).exists():
            image_paths.append(path)

    answer = (
        answer_with_vision(question, context, image_paths)
        if image_paths else _generate_text_answer(question, context)
    )
    return {"answer": answer, "documents": retrieved_docs, "image_paths": image_paths}


def ask_image_rag(image_path: str | Path, question: str = "") -> dict[str, Any]:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    description = analyze_uploaded_image(image_path)
    retrieval_query = (
        f"{question.strip()}\nScreenshot information: {description}"
        if question.strip() else description
    )
    retrieved_docs = get_retriever().invoke(retrieval_query)
    context = format_context(retrieved_docs)
    related_images = []
    for doc in retrieved_docs:
        path = doc.metadata.get("image_path")
        if doc.metadata.get("modality") == "visual" and path and Path(path).exists():
            related_images.append(path)
    all_images = [str(image_path.resolve())] + [
        p for p in related_images if p != str(image_path.resolve())
    ]
    final_question = (
        f"User question: {question or 'Analyze and troubleshoot this screenshot.'}\n\n"
        f"Screenshot analysis:\n{description}"
    )
    answer = answer_with_vision(final_question, context, all_images[:3])
    return {
        "image_description": description,
        "retrieval_query": retrieval_query,
        "answer": answer,
        "documents": retrieved_docs,
        "image_paths": all_images[:3],
    }


def transcribe_audio(audio_path: str | Path) -> str:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    with audio_path.open("rb") as audio_file:
        result = groq_client().audio.transcriptions.create(
            file=(audio_path.name, audio_file.read()),
            model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3"),
            response_format="text",
        )
    return str(result).strip()


def ask_voice_rag(audio_path: str | Path) -> dict[str, Any]:
    transcript = transcribe_audio(audio_path)
    if not transcript:
        raise ValueError("No speech could be transcribed from this audio.")
    result = ask_rag(transcript)
    result["transcript"] = transcript
    return result
