# ASKPDF CLI

A professional command-line interface (CLI) for querying research papers using Retrieval-Augmented Generation (RAG). This system allows users to ask natural language questions and receive accurate answers grounded in the provided PDF documents, with full source citations.

## 🏗 Architecture

The system follows a modern RAG architecture designed for local execution:

| Component | Technology | Description |
| :--- | :--- | :--- |
| **CLI** | `Typer` + `Rich` | Provides a robust, colored terminal interface with streaming output. |
| **Ingestion** | `LangChain`, `pypdf` | Loads PDFs and splits them into semantic chunks. |
| **Chunking** | `SemanticChunker` | Splits text based on semantic similarity (percentile threshold) rather than fixed size, ensuring coherent chunks. |
| **Embeddings** | `HuggingFace` | Uses `all-MiniLM-L6-v2` locally to convert text into vector embeddings. |
| **Vector Store** | `ChromaDB` | persistent local database tailored for fast vector similarity search. |
| **Retrieval** | `EnsembleRetriever` | Hybrid search combining **BM25** (keyword match) and **Chroma** (semantic match) for optimal recall. |
| **Generation** | `Ollama` (Llama 3) | Local Large Language Model that synthesizes answers from retrieved context. |

### Data Flow
1.  **Ingest**: PDF -> Semantic Chunks -> Embeddings -> ChromaDB.
2.  **Query**: User Question -> Hybrid Retrieval (Keywords + Vectors) -> Top-K Context.
3.  **Generate**: Context + Question -> Llama 3 -> Streamed Answer with Citations.

---

## 💡 Design Decisions

### 1. Local-First with Ollama
Utilize **Ollama** running Llama 3 to strictly adhere to the requirement for a local LLM. This ensures:
*   **Privacy**: No data leaves the local machine.
*   **Cost**: Zero API costs.
*   **Offline Capable**: Works without an internet connection (after model download).

### 2. Hybrid Search (BM25 + Vector)
Pure vector search sometimes misses exact keyword matches (e.g., specific acronyms like "ToolMem"). I implemented an **Ensemble Retriever** that weighs Semantic Search (50%) and Keyword Search (50%) equally. This provides the "best of both worlds" ensuring we find specific terms while understanding conceptual intent.

### 3. "Describe the documents" Strategy
To handle broad questions like *"Describe the documents"*, standard RAG fails because it only retrieves small chunks. I implemented a **Smart Global Summary** strategy:
*   The system detects global queries (e.g., "give me an overview").
*   Instead of semantic search, it explicitly fetches the **Introduction/Abstract (Page 0)** of *every* document in the database.
*   It feeds these high-level summaries to the LLM to generate a comprehensive overview of the entire collection.

### 4. Semantic Chunking
Instead of arbitrary 1000-character splits, I use `SemanticChunker`. This uses embeddings to identify "topic shifts" in the text and breaks chunks only when the topic changes. This results in much higher quality context for the LLM.

---

## 📝 Assumptions

1.  **PDF Format**: I assume standard text-based PDFs. OCR for scanned images is not currently implemented.
2.  **Hardware**: The system runs locally. I assume the machine has enough RAM (8GB+) to run Ollama and the embedding model.
3.  **Filenames**: While the system is robust, I assume unique filenames for source tracking.
4.  **Concurrency**: The application is designed as a single-user CLI tool.
5.  **Page 0 Importance**: I assume the first page of a research paper contains the Title/Abstract, which is standard for academic publications.

---

## 📂 Sample Data

The application expects PDF files in the `research_papers/` directory.

**To obtain sample data:**
You can use any PDF research papers. For the purpose of this exercise, you can download papers from [arXiv.org](https://arxiv.org/).

**Example Test Set:**
*   [research_papers]

*If downloading new pdf make sure they are in the `research_papers` folder before running `ingest`.*

---

## 🚀 Setup & Installation

### 1. Prerequisites
*   **Python 3.10** or higher.
*   **Ollama**: Installed and running ([Download Link](https://ollama.com)).

### 2. Prepare Ollama
Pull the required model (Llama 3):
```bash
ollama pull llama3
```
*Ensure the Ollama service is running (`ollama serve`).*

### 3. Install Application
Clone the repository and install dependencies using `uv` (recommended) or `pip`:

```bash
# Clone
git clone git@github.com:Eaglemann/askpdf-cli-rag.git
cd askpdf-cli-rag

# Install dependencies
uv sync
```

---

## 💻 How to Run

### Step 1: Ingest Data
Before asking questions, you must process your PDFs.
```bash
uv run python -m pdf_qa.main ingest
```
*Use `--force` to completely rebuild the database if needed.*

### Step 2: Ask Questions
You can ask a single question directly from the CLI:
```bash
uv run python -m pdf_qa.main ask "What is ToolMem?"
```

### Step 3: Interactive Chat
Enter a conversation mode that remembers your chat history:
```bash
uv run python -m pdf_qa.main chat
```
*Type `exit` to quit the chat.*

---

## 🛠 Troubleshooting

| Issue | Solution |
| :--- | :--- |
| **Connection Refused** | Make sure Ollama is running. Open a terminal and run `ollama serve`. |
| **Model not found** | Run `ollama pull llama3` to download the model. |
| **Vector DB not found** | You skipped the ingestion step. Run `python -m pdf_qa.main ingest` first. |
