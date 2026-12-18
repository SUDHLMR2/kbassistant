# Enterprise Knowledge Assistant with Advanced RAG

An employee knowledge assistant for **Nimbus Technologies** (a fictional company). It answers questions about HR, leave, IT, travel, benefits and code-of-conduct policies, using only the company's own documents. It shows which documents each answer came from, remembers earlier questions so follow-ups work, and says plainly when the answer isn't in the documents.

## Problem Statement

Employees waste time searching long policy documents spread across PDFs, Word files and text pages. A basic "chat with PDF" bot often retrieves the wrong passage, forgets earlier questions and makes up answers. This project builds a more reliable assistant: it searches by meaning and by keyword, reranks the results, remembers the conversation and only answers from the documents.

## Solution Overview

1. **Ingestion:** loads `.pdf`, `.docx`, `.txt` and `.md` files from `data/`, splits them into overlapping chunks, embeds them with a local sentence-transformer model and stores them in a local **FAISS** index.
2. **Hybrid search:** each query runs through **vector (semantic) search** and **BM25 keyword search**. The two result lists are merged with **Reciprocal Rank Fusion (RRF)**.
3. **Reranking:** a **cross-encoder** (`ms-marco-MiniLM-L-6-v2`) scores each candidate chunk together with the query and keeps the top 4.
4. **Conversational memory:** follow-up questions such as *"What about carry-forward?"* are rewritten into standalone questions using recent chat history, before retrieval.
5. **Grounded answer:** the LLM (`gpt-4o-mini`) answers only from the retrieved context, and the source files are cited.
6. **Hallucination handling:** there are two guards. (a) If no chunk passes the reranker relevance threshold, the LLM is not called at all. (b) The LLM is told to reply `NOT_FOUND` when the context doesn't contain the answer. Either way, the user sees a clear "not found" message.
7. **Streamlit UI:** chat, conversation history, a clear/reset button, a button to rebuild the index, the cited sources, an expandable view of the retrieved chunks with their rerank scores, and friendly error messages.

## Architecture

```mermaid
flowchart TD
    A[data/ folder<br/>PDF, DOCX, TXT, MD] --> B[Document Loaders]
    B --> C[RecursiveCharacterTextSplitter<br/>800 chars, 120 overlap]
    C --> D[HuggingFace Embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(FAISS Vector Store)]
    C --> F[(BM25 Index)]

    Q[User question] --> M[Question rewriting<br/>uses chat history]
    H[Conversation memory<br/>last 4 turns] --> M
    M --> V[Vector search top 10]
    M --> K[BM25 search top 10]
    E --> V
    F --> K
    V --> R[Reciprocal Rank Fusion]
    K --> R
    R --> X[Cross-encoder reranker<br/>top 4 + relevance threshold]
    X -->|no relevant chunks| N[Not found message]
    X --> L[GPT-4o-mini<br/>grounded prompt]
    L -->|NOT_FOUND| N
    L --> O[Answer + Sources]
    O --> U[Streamlit UI]
    N --> U
```

## Technology Stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.10+ | Required by the program |
| Framework | LangChain (core, community, openai, huggingface) | Loaders, splitters, vector store, prompt chains |
| LLM | OpenAI `gpt-4o-mini` | Cheap, fast, good at following instructions |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Free, runs locally, no API cost |
| Vector DB | FAISS (local) | Fast, file-based, no server needed |
| Keyword search | BM25 (`rank_bm25`) | Exact terms such as "VPN", "INR", policy names |
| Fusion | Reciprocal Rank Fusion | Merges results without having to rescale the two kinds of score |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Much more precise than comparing embeddings, runs locally |
| UI | Streamlit | Simple chat interface |

## Project Structure

```
kb-assistant/
├── app.py                  # Streamlit UI
├── src/
│   ├── config.py           # settings from environment variables + logging
│   ├── models.py           # cached factories for the embeddings, reranker and LLM
│   ├── ingest.py           # load -> chunk -> embed -> save FAISS index
│   ├── retriever.py        # vector + BM25 -> RRF -> cross-encoder rerank
│   └── chain.py            # memory, question rewriting, grounded answer, citations
├── scripts/
│   └── test_queries.py     # command-line test with sample conversation
├── data/                   # 7 sample company documents (4 formats)
├── vectorstore/            # created by ingest (git-ignored)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
git clone https://github.com/SUDHLMR2/kbassistant.git
cd kbassistant
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# open .env and paste your OpenAI API key
```

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ | – | Your OpenAI API key |
| `OPENAI_MODEL` | | `gpt-4o-mini` | Chat model |
| `EMBEDDING_MODEL` | | `all-MiniLM-L6-v2` | Embedding model |
| `RERANKER_MODEL` | | `ms-marco-MiniLM-L-6-v2` | Cross-encoder |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | | 800 / 120 | Chunking settings |
| `VECTOR_K` / `BM25_K` | | 10 / 10 | Candidates from each search method |
| `RERANK_TOP_N` | | 4 | Chunks passed to the LLM |
| `RERANK_MIN_SCORE` | | -4.0 | Minimum relevance score for a chunk to be used |
| `MEMORY_TURNS` | | 4 | Conversation turns remembered |

## How to Run

```bash
# 1. Build the index (first run downloads ~100 MB of local models)
python -m src.ingest

# 2. Start the app
streamlit run app.py

# Optional: command-line test of the sample conversation
python -m scripts.test_queries
```

To add your own documents, put them in `data/` and click **Rebuild document index** in the sidebar (or run step 1 again).

## Sample Inputs

The `data/` folder contains: `Leave_Policy.pdf`, `Benefits_Guide.pdf`, `Employee_Handbook.docx`, `Code_of_Conduct.docx`, `IT_Security_Policy.txt`, `Company_FAQ.txt`, `Travel_Policy.md`.

| # | Question | What it tests |
|---|---|---|
| 1 | How many days of annual leave do employees get? | Basic retrieval |
| 2 | What about carry-forward? | Conversational memory |
| 3 | What is the hotel limit for international travel? | Exact figures from the documents |
| 4 | How do I reset my VPN password? | Keyword (BM25) retrieval |
| 5 | Can I accept a gift from a vendor? | Code of conduct |
| 6 | Who is the CEO's favourite football team? | Hallucination handling |

## Sample Outputs

================================================================================
Q: How many days of annual leave do employees get?
A: Employees are entitled to 24 days of paid annual leave per calendar year.
Sources: Leave_Policy.pdf, Employee_Handbook.docx
2026-12-18 20:49:31,791 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
2026-12-18 20:49:31,793 | INFO | src.chain | Rewritten question: 'What about carry-forward?' -> 'What is the policyregarding carrying forward unused annual leave days?'
Batches: 100%|███████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  2.83it/s]
2026-12-18 20:49:32,169 | INFO | src.retriever | Query='What is the policy regarding carrying forward unused annualleave days?' | candidates=12 | top=[('Leave_Policy.pdf', 6.03), ('Leave_Policy.pdf', 3.08), ('Leave_Policy.pdf', -0.62), ('Employee_Handbook.docx', -9.33)]
2026-12-18 20:49:34,180 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
================================================================================
Q: What about carry-forward?
(rewritten: What is the policy regarding carrying forward unused annual leave days?)
A: - A maximum of 10 unused annual leave days may be carried forward to the next calendar year.
- Carried-forward days must be used by 31 March of the following year, after which they lapse.
- Unused leave above the 10-day carry-forward limit is not paid out, except at the time of resignation, when up to 15 days of unused annual leave are encashed at the basic salary rate.
Sources: Leave_Policy.pdf
2026-12-18 20:49:35,605 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
2026-12-18 20:49:35,607 | INFO | src.chain | Rewritten question: 'What is the hotel limit for international travel?' -> 'What is the hotel limit for international travel?'
Batches: 100%|███████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  3.29it/s]
2026-12-18 20:49:35,929 | INFO | src.retriever | Query='What is the hotel limit for international travel?' | candidates=10 | top=[('Travel_Policy.md', 6.88), ('Travel_Policy.md', -3.81), ('Travel_Policy.md', -10.84), ('Leave_Policy.pdf', -10.9)]
2026-12-18 20:49:37,137 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
================================================================================
Q: What is the hotel limit for international travel?
A: - International hotel limit is USD 180 per night.
- In New York, London, Singapore, Tokyo, and Zurich, the limit is USD 250 per night.
Sources: Travel_Policy.md
2026-12-18 20:49:38,660 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
2026-12-18 20:49:38,662 | INFO | src.chain | Rewritten question: 'How often must I change my password?' -> 'How often must employees change their passwords?'
Batches: 100%|███████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  2.99it/s]
2026-12-18 20:49:39,014 | INFO | src.retriever | Query='How often must employees change their passwords?' | candidates=12 | top=[('IT_Security_Policy.txt', 3.71), ('IT_Security_Policy.txt', 0.85), ('Employee_Handbook.docx', -6.04),('Benefits_Guide.pdf', -8.15)]
2026-12-18 20:49:40,110 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
================================================================================
Q: How often must I change my password?
(rewritten: How often must employees change their passwords?)
A: Employees must change their passwords every 90 days.
Sources: IT_Security_Policy.txt
2026-12-18 20:49:40,898 | INFO | httpx2 | HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"
2026-12-18 20:49:40,900 | INFO | src.chain | Rewritten question: "Who is the CEO's favourite football team?" -> "What is the CEO's favourite football team?"
Batches: 100%|███████████████████████████████████████████████████████████████████████| 1/1 [00:00<00:00,  3.07it/s]
2026-12-18 20:49:41,245 | INFO | src.retriever | Query="What is the CEO's favourite football team?" | candidates=11| top=[('Leave_Policy.pdf', -11.12), ('Leave_Policy.pdf', -11.17), ('Benefits_Guide.pdf', -11.23), ('Benefits_Guide.pdf', -11.23)]
================================================================================
Q: Who is the CEO's favourite football team?
(rewritten: What is the CEO's favourite football team?)
A: I couldn't find this information in the company documents. Please contact HR (hr@nimbustech.example) or the IT Service Desk for help.
Sources: -


## Key Design Decisions

- **Own Reciprocal Rank Fusion instead of LangChain's `EnsembleRetriever`:** the fusion is short and transparent, and works the same across LangChain versions. RRF uses rank positions, not raw scores, so the different scales of FAISS distances and BM25 scores don't matter.
- **Cross-encoder reranking:** the first search stage is fast but approximate. The cross-encoder reads the query and each chunk together, so it is more accurate. It only scores about 20 candidates, so it stays fast on a CPU.
- **Question rewriting for memory:** the search uses the rewritten standalone question. If it used the raw follow-up, a question like "What about carry-forward?" would retrieve the wrong passages.
- **Two hallucination guards:** a relevance threshold before the LLM is called (no cost, no chance to make things up) plus a `NOT_FOUND` instruction to the LLM.
- **Local embeddings and reranker:** the only paid component is the LLM. Embedding cost is zero, and documents are not sent anywhere for embedding.
- **Configuration through environment variables:** no settings are hard-coded, and secrets stay in `.env`, which git ignores.

## Limitations

- Answers are only as good as the documents. If a document is out of date, the answers will be too.
- Scanned PDFs (images) are not supported; OCR is not implemented.
- `RERANK_MIN_SCORE` was set by hand and may need adjusting for other documents.
- Memory is per browser session and is lost on refresh; there is no persistent user history.
- The index is rebuilt in full rather than updated per document.
- There is no authentication or access control on documents.
