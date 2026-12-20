# 📚 DocuMind AI — Intelligent Document Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that allows users to upload PDF and DOCX documents, ask questions, and receive context-aware answers using a locally running Large Language Model.

## 🚀 Features

- PDF and DOCX document ingestion
- Automatic text extraction and chunking
- Semantic embeddings using Sentence Transformers
- FAISS vector database for similarity search
- Local LLM inference using Ollama
- Chat-style Streamlit interface
- Conversation history during the session
- Source references with page information
- Automated unit tests

## 🏗️ Architecture

```text
PDF / DOCX
    |
    v
Document Loader
    |
    v
Text Chunking
    |
    v
Embedding Engine
    |
    v
FAISS Vector Store
    |
    v
Document Retrieval
    |
    v
Ollama LLM
    |
    v
Context-Aware Answer
    |
    v
Streamlit Chat Interface
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | User interface |
| LangChain | LLM integration |
| Ollama | Local LLM inference |
| Llama 3.2 3B | Language model |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| PyTorch | Machine learning backend |
| Pytest | Automated testing |

## 💻 Installation

### 1. Clone the repository

```bash
git clone https://github.com/nimmala-narasimha/DocuMind-AI.git
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and start Ollama

Download Ollama from https://ollama.com/

Pull the model:

```bash
ollama pull llama3.2:3b
```

### 6. Run the application

```bash
streamlit run app.py
```

## 🧪 Testing

Run the automated test suite:

```bash
python -m pytest -v
```

**Current test result: 15 passed.**

## 🎯 Project Objective

The objective of DocuMind AI is to demonstrate practical implementation of Retrieval-Augmented Generation by combining document processing, semantic search, vector databases, and local LLM inference.

## 👨‍💻 Developer

**Python | AI | Backend Development**


## Application Screenshot

![DocuMind AI Dashboard](assets/screenshots/documind-dashboard.png)
