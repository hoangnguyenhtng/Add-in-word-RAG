# Word RAG Legal Document Assistant

Microsoft Word add-in prototype for Vietnamese legal-document question answering with Gemini and Pinecone retrieval.

**Repository:** `word-rag-legal-assistant`  
**Technology:** Python, FastAPI/Uvicorn, Gemini, Pinecone, Office add-in manifest, HTML/JavaScript  
**Visibility:** Public  

Research prototype for retrieval-assisted document work, not a legal authority.

[Original detailed guide](README.vi.md)

## Key features

- Question answering from document content and a knowledge base.
- Gemini-based generation and Pinecone vector retrieval.
- Office add-in manifest and web taskpane with a Python backend.

## Project workflow

Word taskpane → backend request → vector retrieval → grounded prompt → generated answer for review.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`backend/server.py`](backend/server.py) | Backend service |
| [`web/taskpane.html`](web/taskpane.html) | Word add-in taskpane |
| [`web/taskpane.js`](web/taskpane.js) | Taskpane logic |
| [`word-rag-addin.manifest.xml`](word-rag-addin.manifest.xml) | Office add-in manifest |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Getting started

Use the GitHub **Code** menu to copy the current clone URL, clone the repository, and open its root folder. Follow the environment and project-specific instructions below.

From the repository root, use an isolated development environment and the commands appropriate for your platform.

```bash
python -m venv .venv
# Activate .venv (Windows: .\.venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Follow the original guide for backend launch, HTTPS/Office sideloading and service configuration. Never commit API keys or confidential documents; generated answers require independent verification. A committed venv is not portable.

## Verification checklist

Use synthetic text and an authorized test index. Verify manifest sideload, retrieval of relevant sources, behavior on no matching evidence and service errors; independently review all legal answers.

These are recommended verification steps, not a claim that this README update executed builds, tests or device integration. Record the environment, inputs and observed results before relying on the project.

## License and attribution

No root-level license file was found during this review. Do not assume permission to redistribute; retain original credits and check licenses in nested projects, external libraries and assets.
