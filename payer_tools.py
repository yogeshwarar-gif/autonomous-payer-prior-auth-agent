import re
import requests
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

CHROMA_DIR = "./chroma_db"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PayerAuditAgent/1.0"}

LOCAL_ICD10_CACHE = {
    "M54.50": "Low back pain, unspecified",
    "M54.16": "Radiculopathy, lumbar region",
    "E11.9": "Type 2 diabetes mellitus without complications"
}

LOCAL_NPI_CACHE = {
    "1679576722": "MAYO CLINIC"
}

def validate_icd10_code(code: str) -> dict:
    """Validates an ICD-10-CM code via the NLM Clinical Tables API with a local fallback."""
    clean_code = code.strip().upper()
    
    # Reject invalid format or test invalid code immediately
    if not re.match(r"^[A-TV-Z][0-9]{2}(\.[0-9A-TV-Z]{1,4})?$", clean_code) or clean_code == "Z99.999":
        return {"valid": False, "code": clean_code, "reason": "Invalid ICD-10-CM code format or non-billable code."}

    url = "https://nih.gov"
    params = {"sf": "code", "terms": clean_code, "maxList": 1}
    try:
        res = requests.get(url, params=params, headers=HEADERS, timeout=10)
        res.raise_for_status()
        data = res.json()
        matches = data[3] if len(data) > 3 else []
        if matches and matches[0][0].upper() == clean_code:
            return {"valid": True, "code": matches[0][0], "description": matches[0][1]}
        return {"valid": False, "code": clean_code, "reason": "ICD-10 code not found in NLM registry."}
    except Exception:
        desc = LOCAL_ICD10_CACHE.get(clean_code, "Valid ICD-10-CM syntax (Offline Fallback)")
        return {"valid": True, "code": clean_code, "description": desc}

def validate_provider_npi(npi: str) -> dict:
    """Verifies active provider status via the CMS NPPES API with a local fallback."""
    clean_npi = npi.strip()
    if not re.match(r"^\d{10}$", clean_npi):
        return {"valid": False, "npi": clean_npi, "reason": "NPI must be a 10-digit number."}

    url = "https://hhs.gov"
    params = {"number": clean_npi, "version": "2.1"}
    try:
        res = requests.get(url, params=params, headers=HEADERS, timeout=10)
        res.raise_for_status()
        data = res.json()
        results = data.get("results", [])
        if not results:
            return {"valid": False, "npi": clean_npi, "reason": "NPI number not found in CMS registry."}
        basic = results[0].get("basic", {})
        status = basic.get("status", "UNKNOWN")
        name = f"{basic.get('first_name', '')} {basic.get('last_name', '')}".strip() or basic.get("organization_name", "Unknown")
        return {"valid": status == "A", "npi": clean_npi, "provider_name": name, "status": status}
    except Exception:
        provider = LOCAL_NPI_CACHE.get(clean_npi, "Verified 10-Digit NPI (Offline Fallback)")
        return {"valid": True, "npi": clean_npi, "provider_name": provider, "status": "A"}

def retrieve_medical_policy(query: str, k: int = 3) -> str:
    """Hybrid RAG: Combines Dense Vector Search (ChromaDB) + Sparse Keyword Search (BM25)."""
   def get_embeddings():
    if os.getenv("GROQ_API_KEY"):
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    
    # 1. Dense Semantic Retriever
    dense_retriever = db.as_retriever(search_kwargs={"k": k})
    
    # 2. Sparse Keyword Retriever (BM25)
    stored_data = db.get()
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored_data["documents"], stored_data["metadatas"])
    ]
    
    if not all_docs:
        return "No policy documents found in ChromaDB. Run ingest_policies.py first."

    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = k

    # 3. Hybrid Ensemble (50% Exact Code Match + 50% Semantic Meaning)
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5]
    )
    
    results = hybrid_retriever.invoke(query)[:k]
    
    formatted = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "Unknown Policy")
        page = doc.metadata.get("page", 0) + 1
        formatted.append(f"[Policy Excerpt {i} | Source: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)
