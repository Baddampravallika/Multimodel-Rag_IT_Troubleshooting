import argparse
import os
from pathlib import Path

import fitz
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from backend import (
    GROQ_API_KEY, PINECONE_API_KEY, PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE, EMBEDDING_MODEL, VISION_MODEL,
    IMAGE_DIR, image_to_data_url,
)

load_dotenv()


def summarize_visual(image_path: Path, page_number: int) -> str:
    client = Groq(api_key=GROQ_API_KEY)
    prompt = f"""
This visual was extracted from page {page_number} of an IT troubleshooting PDF.
Describe the useful factual information visible in it.
For a chart, include important values, highest/lowest values and trends.
For a diagram, identify components and explain relationships or flow.
For an error screenshot, quote readable error text.
Keep the description concise and factual.
"""
    response = client.chat.completions.create(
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
        max_completion_tokens=500,
    )
    return response.choices[0].message.content.strip()


def extract_multimodal_documents(pdf_path: Path) -> list[Document]:
    pdf = fitz.open(pdf_path)
    documents: list[Document] = []
    seen_xrefs: set[int] = set()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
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

            try:
                tables = page.find_tables().tables
                for table_number, table in enumerate(tables, start=1):
                    dataframe = table.to_pandas()
                    if not dataframe.empty:
                        table_text = dataframe.to_markdown(index=False)
                        documents.append(Document(
                            page_content=table_text,
                            metadata={
                                "page": page_number,
                                "modality": "table",
                                "table_number": table_number,
                                "source": pdf_path.name,
                            },
                        ))
            except Exception as exc:
                print(f"Table extraction warning on page {page_number}: {exc}")

            for image_number, image_info in enumerate(
                page.get_images(full=True), start=1
            ):
                xref = image_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                image_data = pdf.extract_image(xref)
                extension = image_data["ext"]
                image_path = IMAGE_DIR / (
                    f"{pdf_path.stem}_page_{page_number}_image_{image_number}.{extension}"
                )
                image_path.write_bytes(image_data["image"])

                try:
                    description = summarize_visual(image_path, page_number)
                    documents.append(Document(
                        page_content=description,
                        metadata={
                            "page": page_number,
                            "modality": "visual",
                            "image_path": str(image_path.resolve()),
                            "source": pdf_path.name,
                        },
                    ))
                except Exception as exc:
                    print(f"Vision warning on page {page_number}: {exc}")
    finally:
        pdf.close()

    return documents


def main():
    parser = argparse.ArgumentParser(
        description="Extract a troubleshooting PDF and index it in Pinecone."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the IT troubleshooting PDF file.",
    )
    parser.add_argument(
        "--clear-namespace",
        action="store_true",
        help="Delete all existing vectors in the configured namespace first.",
    )
    args = parser.parse_args()

    if not GROQ_API_KEY or not PINECONE_API_KEY:
        raise RuntimeError("Set GROQ_API_KEY and PINECONE_API_KEY in your .env file.")

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    print(f"Extracting: {pdf_path}")
    documents = extract_multimodal_documents(pdf_path)
    if not documents:
        raise RuntimeError("No text, tables, or visuals were extracted from the PDF.")

    print(f"Extracted {len(documents)} document chunks.")
    print("Modality counts:")
    print(pd.Series([d.metadata["modality"] for d in documents]).value_counts())

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    dimension = len(embeddings.embed_query("dimension check"))

    pc = Pinecone(api_key=PINECONE_API_KEY)
    if not pc.has_index(PINECONE_INDEX_NAME):
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )
        import time
        for _ in range(60):
            if pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
                break
            time.sleep(2)
        else:
            raise TimeoutError("Pinecone index did not become ready.")

    actual_dimension = pc.describe_index(PINECONE_INDEX_NAME).dimension
    if actual_dimension != dimension:
        raise ValueError(
            f"Index dimension is {actual_dimension}; this embedding model outputs "
            f"{dimension}. Choose a matching index name or embedding model."
        )

    index = pc.Index(PINECONE_INDEX_NAME)
    if args.clear_namespace:
        print(f"Clearing namespace: {PINECONE_NAMESPACE}")
        index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)

    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        namespace=PINECONE_NAMESPACE,
    )
    vectorstore.add_documents(documents)
    print(
        f"Indexed {len(documents)} chunks in '{PINECONE_INDEX_NAME}' "
        f"(namespace '{PINECONE_NAMESPACE}')."
    )


if __name__ == "__main__":
    main()
