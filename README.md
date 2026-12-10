# 🏥 Autonomous Healthcare Payer Prior Authorization & Policy Audit Agent

[![Python 3.10+](https://shields.io)](https://python.org)
[![LangGraph](https://shields.io)](https://github.com)
[![Ollama](https://shields.io)](https://ollama.com)
[![MCP](https://shields.io)](https://modelcontextprotocol.io)
[![Streamlit](https://shields.io)](https://streamlit.io)

A **100% local, HIPAA-friendly multi-agent utilization management system** for healthcare payers. It automates **Prior Authorization (PA) clinical reviews** by validating diagnosis/provider codes against federal registries, retrieving CMS Coverage Determinations via **Hybrid RAG (ChromaDB + BM25)**, and issuing audit-ready determinations (`APPROVED` or `DENIED`) backed by **Neuro-Symbolic Pydantic logic** and a **Reflection compliance critic loop**.

> **Zero External PHI Exposure & \$0 Inference Cost:** Designed to run completely locally via Ollama (`qwen2.5:3b` + `nomic-embed-text`) with an optional cloud fallback (`Groq`) for live Streamlit demos.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Submit PA Request<br/>Streamlit UI / MCP Client] --> B[LangGraph Orchestrator]
    B --> C{Node 1: Intake Gate<br/>ICD-10 & NPI Valid?}
    C -- "Invalid (Fail Fast ~1.5s)" --> D[Reject Intake Request]
    C -- "Valid" --> E[Node 2: Hybrid RAG Policy Search<br/>ChromaDB Dense + BM25 Keyword]
    E --> F[Node 3: Neuro-Symbolic Adjudicator<br/>Pydantic Extraction + Deterministic Rules]
    F --> G[Node 4: Compliance Critic<br/>Citation & Policy Grounding Audit]
    G -- "Missing Citation (Self-Correct)" --> F
    G -- "Verified" --> H[Issue Audit-Ready Determination Memo]
```

### Why This Architecture?
* **Deterministic State Machine over Open-Ended ReAct:** In regulated payer environments, an LLM cannot be left to decide whether it feels like checking a provider's NPI or medical policy. Using **LangGraph** enforces mandatory intake gates and policy retrieval while reserving LLM compute strictly for clinical extraction and compliance auditing.
* **Hybrid RAG (`ChromaDB` + `BM25`):** Fuses dense semantic embeddings (`nomic-embed-text`) with sparse `BM25` keyword matching via Reciprocal Rank Fusion so exact billing codes (`CPT 72148`, `LCD L34220`) never get confused with clinically similar procedures.
* **Neuro-Symbolic Adjudication (`Pydantic` + Python Rules):** Lightweight local models (`3B` parameters) frequently struggle with boolean `OR` exceptions when negative exclusions exist in policy text. The LLM extracts structured boolean clinical facts (`conservative_therapy_6wks_met`, `red_flag_symptoms_met`) while Python executes payer coverage rules deterministically.
* **Model Context Protocol (`FastMCP`):** Exposes ICD-10 validation, CMS NPI verification, and Hybrid RAG policy search as standardized MCP tools (`payer_mcp_server.py`), decoupling payer data tools from the orchestration layer.

---

## 📊 Iterative Engineering & Evaluation Benchmarks (`evals.py`)

Using a 6-case synthetic payer benchmark suite covering conservative-therapy denials, red-flag emergency approvals (cauda equina, malignancy history), and intake rejections, the system was iteratively refined:

| Iteration | Engineering Change | Decision Accuracy | Policy Citation Grounding | Avg. Latency (Local CPU) |
| :--- | :--- | :---: | :---: | :---: |
| **v1 (Baseline)** | Free-text prompt (`qwen2.5:3b`) + 2 critic loops | 50.0% (3/6) | 100.0% | 34.15s |
| **v2 (Prompt Tuning)** | Explicit `OR`-logic rules + 1 max critic revision | 66.7% (4/6) | 100.0% | 20.20s |
| **v3 (Neuro-Symbolic)** | **Pydantic structured extraction + deterministic Python rules** | **100.0% (6/6)** | **100.0%** | **~18.50s** |

*(Note: Deterministic intake rejections for invalid ICD-10 and NPI codes execute in **< 2.0 seconds** without invoking LLM inference.)*

---

## 📸 Application Screenshots

*(Add 2 screenshots of your Streamlit UI here after pushing to GitHub)*
* `docs/screenshot_denied.png` — **Case 1:** Acute low back pain (< 6 weeks, no red flags) -> `DENIED` citing `LCD L34220, Section 2`.
* `docs/screenshot_approved.png` — **Case 2:** Chronic lumbar radiculopathy failing 8 weeks of physical therapy -> `APPROVED` citing `LCD L34220, Section 1`.

---

## 🛠️ Tech Stack

* **Agent Orchestration:** LangGraph (Stateful graph, conditional routing, reflection critic loop)
* **Local LLM & Embeddings:** Ollama (`qwen2.5:3b` for structured extraction, `nomic-embed-text` for embeddings)
* **Hybrid RAG & Vector Store:** ChromaDB + `rank_bm25` (`EnsembleRetriever` with Reciprocal Rank Fusion)
* **Tool Protocol:** Model Context Protocol (`FastMCP` server in `payer_mcp_server.py`)
* **External Healthcare Registries:** NLM Clinical Tables API (ICD-10-CM) & CMS NPPES Registry API (NPI) with resilient local fallbacks
* **Frontend & Evaluation:** Streamlit + custom `evals.py` benchmark suite

---

## 🚀 Quickstart (Run Locally for \$0)

### 1. Prerequisites
Install [Ollama](https://ollama.com) and pull the required local models:
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 2. Clone & Install Dependencies
```bash
git clone https://github.com<your-username>/autonomous-payer-prior-auth-agent.git
cd autonomous-payer-prior-auth-agent

python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Index Payer Medical Policies (ChromaDB)
Place any CMS Local/National Coverage Determination (LCD/NCD) PDFs inside `./policies/` (or let the script generate a sample `LCD L34220` Lumbar MRI policy automatically):
```bash
python ingest_policies.py
```

### 4. Launch the Streamlit Reviewer Dashboard
```bash
streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```
Open **http://127.0.0.1:8502** in your browser and test the built-in clinical presets.

### 5. Run the Automated Evaluation Benchmark
```bash
python evals.py
```

---

## 🔌 Connecting via Model Context Protocol (MCP)

To expose the healthcare payer tools (`check_icd10`, `check_provider_npi`, `search_medical_policy`) to **Claude Desktop**, **Cursor**, or any MCP client, add this to your MCP configuration:

```json
{
  "mcpServers": {
    "healthcare-payer-tools": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/autonomous-payer-prior-auth-agent/payer_mcp_server.py"]
    }
  }
}
```

---

## 📂 Repository Structure

```text
autonomous-payer-prior-auth-agent/
├── policies/               # CMS LCD/NCD coverage policy PDFs/text files
├── ingest_policies.py      # Document chunking & ChromaDB indexing pipeline
├── payer_tools.py          # Hybrid RAG (ChromaDB + BM25) & NLM/CMS API validators
├── payer_mcp_server.py     # FastMCP server exposing payer tools over stdio
├── payer_agent.py          # LangGraph state machine, Pydantic adjudicator & critic loop
├── app.py                  # Streamlit interactive payer reviewer dashboard
├── evals.py                # Automated 6-case benchmark & latency suite
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## ⚠️ Disclaimer
*This project is a technical portfolio prototype built using public CMS coverage policies and synthetic, de-identified clinical scenarios. It is intended for educational and engineering demonstration purposes only and does not constitute medical advice or official coverage determination.*
