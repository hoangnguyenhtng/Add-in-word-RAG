# Word RAG AI Assistant

Microsoft Word add-in prototype for Vietnamese legal-document question answering with Gemini and Pinecone retrieval.

Research prototype for retrieval-assisted document work, not a legal authority.

[Original detailed guide](README.vi.md)

## Key features

- Question answering from document content and a knowledge base.
- Gemini-based generation and Pinecone vector retrieval.
- Office add-in manifest and web taskpane with a Python backend.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`backend/server.py`](backend/server.py) | Backend service |
| [`web/taskpane.html`](web/taskpane.html) | Word add-in taskpane |
| [`web/taskpane.js`](web/taskpane.js) | Taskpane logic |
| [`word-rag-addin.manifest.xml`](word-rag-addin.manifest.xml) | Office add-in manifest |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Getting started

From the repository root, use an isolated development environment and the commands appropriate for your platform.

```bash
python -m venv .venv
# Activate .venv (Windows: .\.venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Follow the original guide for backend launch, HTTPS/Office sideloading and service configuration. Never commit API keys or confidential documents; generated answers require independent verification. A committed venv is not portable.

## Validation and maintenance

The README describes the existing files and documentation. Runtime behavior, dependencies and deployment readiness need to be verified in the target environment before relying on this project.
