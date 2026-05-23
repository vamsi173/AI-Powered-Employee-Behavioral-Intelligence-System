# 🧠 AI-Powered Employee Behavioral Intelligence System

An advanced, high-performance **AI Behavioral Intelligence and HR Analytics Platform** built with **Streamlit**, **LangChain**, and **FAISS**. This system allows HR and analytics teams to query employee behavior records, workplace metrics, and yearly attendance patterns using natural language.

---

## ⚡ Supercharged Performance Optimizations

The ingestion and retrieval layers have been highly optimized to deliver **sub-second responses** and lightning-fast index building:

1. **Local Offline Embeddings**: Migrated from network-based cloud embeddings to local offline **`HuggingFaceEmbeddings` (model: `all-MiniLM-L6-v2`)**. This removes all Google Gemini API `429 Quota Exceeded` limits, eliminates network latency, and runs 100% free offline.
2. **Pronoun Resolution & Context Preservation**: Resolves ambiguous pronouns (`they`, `their`, `them`) inside raw data into explicit names (e.g. `Employee Nathan Garcia`), guaranteeing RAG query precision.
3. **Unbroken Chunk Alignment**: Ingestion chunk sizes are optimized (`chunk_size=1500`) to match individual record layouts. Records are kept whole as single chunks, preventing metadata and name separation.
4. **Streamlit Resource Caching**: Leverages `@st.cache_resource` in-memory loaders for retrievers and LLM clients. The vector index is cached directly in RAM, reducing subsequent query response times to **under 0.1 seconds**.

---

## ⚙️ System Configuration Features

* **Dual LLM Provider System**: Easily toggle between **Claude AI (Anthropic)** and **Gemini AI (Google)** from the sidebar depending on your active key.
* **Custom API Gateway Routing**: Full built-in support for proxy gateways (e.g., `https://gw.claudeapi.com`). Dynamically configured to route traffic to active distributor channels such as **`claude-sonnet-4-6`**.

---

## 🛠️ Tech Stack
* **Frontend**: Streamlit (Reactive UI)
* **LLM Engine**: ChatAnthropic (Claude) & ChatGoogleGenerativeAI (Gemini)
* **Vector Store**: FAISS (Facebook AI Similarity Search)
* **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`)
* **Framework**: LangChain

---

## 🚀 Quick Start Guide

### 1. Installation
Clone the repository and install all dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Configuration
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_key_here
ANTHROPIC_API_KEY=your_claude_key_here

# Support for Custom Gateway Proxies (Optional)
ANTHROPIC_BASE_URL=https://gw.claudeapi.com
```

### 3. Run Streamlit App
Launch the interactive web platform:
```bash
python -m streamlit run app.py
```

### 4. Build Vector Database
Open the sidebar panel in your browser, select the desired records, and click **"Process Data & Build Index"**. The local FAISS database will compile in a few seconds.
