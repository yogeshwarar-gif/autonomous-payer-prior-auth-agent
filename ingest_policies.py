import os
from langchain_community.document_loaders import PyPDFDirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

POLICY_DIR = "./policies"
CHROMA_DIR = "./chroma_db"

def create_sample_policy_if_empty():
    """Creates a sample CMS LCD policy text file if policies/ is empty."""
    if not os.listdir(POLICY_DIR):
        sample_path = os.path.join(POLICY_DIR, "LCD_L34220_Lumbar_MRI.txt")
        with open(sample_path, "w") as f:
            f.write(
                "CMS Local Coverage Determination (LCD) L34220: MRI of the Lumbar Spine (CPT 72148)\n"
                "Section 1 - Coverage Indications and Medical Necessity:\n"
                "MRI of the lumbar spine (CPT 72148) is considered medically necessary when ANY of the following criteria are met:\n"
                "1. Persistent low back pain (ICD-10 M54.50 or M54.16) that has failed at least 6 weeks of documented conservative therapy (physical therapy, NSAIDs, or structured home exercise).\n"
                "2. Presence of red flag symptoms: cauda equina syndrome, progressive neurological deficit, suspected spinal infection, or history of malignancy.\n"
                "Section 2 - Limitations and Exclusions:\n"
                "Imaging is NOT medically necessary for acute uncomplicated low back pain of less than 6 weeks duration without red flag symptoms.\n"
            )
        print(f"Created sample policy at {sample_path}")

def ingest():
    create_sample_policy_if_empty()
    
    docs = []
    # Load any PDFs in policies/
    pdf_loader = PyPDFDirectoryLoader(POLICY_DIR)
    docs.extend(pdf_loader.load())
    
    # Also load any .txt sample policies
    for fname in os.listdir(POLICY_DIR):
        if fname.endswith(".txt"):
            docs.extend(TextLoader(os.path.join(POLICY_DIR, fname)).load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

def get_embeddings():
    if os.getenv("GROQ_API_KEY"):
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return OllamaEmbeddings(model="nomic-embed-text")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"Successfully indexed {len(chunks)} policy chunks into {CHROMA_DIR}.")

if __name__ == "__main__":
    ingest()
