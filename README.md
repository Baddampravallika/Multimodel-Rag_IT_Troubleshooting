# Multimodal IT Troubleshooting Assistant

This VS Code project is migrated from the uploaded `Agentic_AI_Projectf(1).ipynb`.

## Included workflow

- Extracts PDF text, tables, and embedded images.
- Uses Groq vision to summarize extracted visuals before indexing.
- Creates normalized Hugging Face sentence-transformer embeddings.
- Stores and retrieves chunks from Pinecone.
- Answers text questions with Groq through LangChain.
- Analyzes uploaded screenshots, retrieves related PDF passages, and answers with a vision model.
- Transcribes uploaded audio with Groq Whisper and sends the transcript through RAG.
- Provides a Streamlit interface for all three input types.

This is the multimodal RAG stage. It does **not** yet execute commands or make changes to a user's computer. Decision, execution-with-approval, and verification agents should be added as a later stage.

## 1. Open in VS Code

Extract the ZIP and open the `Multimodal_IT_Troubleshooting_VSCode` folder in VS Code.

Open **Terminal → New Terminal**.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Configure API keys

Copy `.env.example` to a new file named `.env`.

Fill in your own:
- `GROQ_API_KEY`
- `PINECONE_API_KEY`

Do not share `.env` or upload it to GitHub.

## 3. Add your PDF

Put your IT troubleshooting PDF in the project folder, for example:

```text
data/pdfs/IT Support Troubleshooting Reference Guide.pdf
```

## 4. Index the PDF once

With the virtual environment activated:

```powershell
python ingest.py --pdf "data/pdfs/IT Support Troubleshooting Reference Guide.pdf"
```

To delete the configured Pinecone namespace before re-indexing:

```powershell
python ingest.py --pdf "data/pdfs/IT Support Troubleshooting Reference Guide.pdf" --clear-namespace
```

**Important:** `--clear-namespace` deletes all vectors in the namespace configured in `.env`. Use it only if that namespace is dedicated to this project.

The embedding model in the notebook, `sentence-transformers/all-MiniLM-L6-v2`, outputs 384 dimensions. The code checks the Pinecone index dimension and stops with a clear message if it does not match. If you already created an index with a different dimension, use a new `PINECONE_INDEX_NAME` in `.env`.

## 5. Start Streamlit

```powershell
streamlit run app.py
```

Streamlit opens the local app in your browser. Keep the terminal running while using it.

## Project files

```text
app.py                  Streamlit user interface
backend.py              RAG, screenshot analysis, and audio transcription
ingest.py               PDF extraction and Pinecone indexing
requirements.txt        Python dependencies
.env.example            Environment-variable template
data/pdfs/              Put source PDF files here
data/extracted_images/  Images extracted from the PDF
uploads/                Temporary user uploads
```

## Troubleshooting

- **Missing API key:** confirm `.env` is in the same folder as `app.py` and `ingest.py`.
- **No vectors / empty results:** run `python ingest.py --pdf "path-to-your.pdf"` before opening the app.
- **Pinecone dimension mismatch:** change `PINECONE_INDEX_NAME` to a new index name or use the same embedding model as the existing index.
- **Groq model unavailable:** confirm the model names enabled for your Groq account and update `TEXT_MODEL` or `VISION_MODEL` in `.env`.
- **Missing source images after moving computers:** run the PDF ingestion again on that computer so extracted images are recreated locally.

## Notes about the notebook migration

The notebook contained multiple conflicting audio transcription approaches. This project uses the Groq Whisper API (`whisper-large-v3`) consistently. It also implements `analyze_uploaded_image`, which the notebook's `ask_image_rag` function called but the visible notebook cells did not define.
