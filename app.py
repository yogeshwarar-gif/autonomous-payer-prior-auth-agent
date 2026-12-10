import time
import streamlit as st
from payer_agent import payer_app
import os
from ingest_policies import ingest

if not os.path.exists("./chroma_db"):
    with st.spinner("Indexing CMS medical coverage policies..."):
        ingest()

st.set_page_config(
    page_title="Payer Prior Auth Audit Agent",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Autonomous Prior Authorization & Policy Audit Agent")
st.caption("100% Local HIPAA-Friendly Inference (Ollama Qwen 2.5 + Hybrid ChromaDB/BM25 RAG + NLM/CMS APIs)")

# Preset test cases for quick demos
PRESETS = {
    "Case 1: Acute Back Pain (Expected: DENIED / PENDED)": {
        "cpt": "72148",
        "icd10": "M54.50",
        "npi": "1679576722",
        "note": (
            "45yo male with acute low back pain for 2 weeks after lifting boxes. "
            "No numbness, weakness, bowel/bladder changes, or cancer history. "
            "Prescribed ibuprofen today; requesting Lumbar Spine MRI."
        )
    },
    "Case 2: Failed 8-Wk Physical Therapy (Expected: APPROVED)": {
        "cpt": "72148",
        "icd10": "M54.16",
        "npi": "1679576722",
        "note": (
            "52yo female with chronic lumbar radiculopathy (M54.16) radiating to left leg. "
            "Completed 8 weeks of documented physical therapy and daily NSAIDs with no relief. "
            "Requesting Lumbar Spine MRI (CPT 72148) for surgical evaluation."
        )
    },
    "Case 3: Invalid ICD-10 Code (Expected: INTAKE REJECTED)": {
        "cpt": "72148",
        "icd10": "Z99.999",
        "npi": "1679576722",
        "note": "Patient presents with lower back pain for 10 weeks despite physical therapy."
    }
}

# Sidebar for Demo Presets & Policy Upload
with st.sidebar:
    st.header("📋 Demo Test Cases")
    selected_preset = st.selectbox("Load a sample clinical scenario:", list(PRESETS.keys()))
    preset_data = PRESETS[selected_preset]
    
    st.divider()
    st.markdown("**Architecture Pipeline:**")
    st.markdown(
        "1. **Intake Gate:** NLM ICD-10 & CMS NPI APIs\n"
        "2. **Hybrid RAG:** ChromaDB + BM25 Policy Search\n"
        "3. **Adjudicator:** Qwen 2.5 Clinical Evaluation\n"
        "4. **Compliance Critic:** Citation & Rule Audit Loop"
    )

# Main Input Form
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Prior Authorization Request")
    c1, c2, c3 = st.columns(3)
    cpt_code = c1.text_input("CPT / HCPCS Code", value=preset_data["cpt"])
    icd10_code = c2.text_input("ICD-10 Diagnosis", value=preset_data["icd10"])
    provider_npi = c3.text_input("Ordering Provider NPI", value=preset_data["npi"])
    
    patient_note = st.text_area(
        "Clinical Chart Note (Synthetic / De-identified)",
        value=preset_data["note"],
        height=180
    )
    
    run_btn = st.button("🚀 Run Prior Authorization Audit", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Audit-Ready Determination")
    
    if run_btn:
        start_time = time.time()
        with st.status("Running Multi-Agent Payer Workflow...", expanded=True) as status:
            st.write("🔍 Validating ICD-10 code & Provider NPI via federal APIs...")
            
            initial_state = {
                "patient_note": patient_note,
                "icd10_code": icd10_code,
                "cpt_code": cpt_code,
                "provider_npi": provider_npi,
                "revision_count": 0
            }
            
            result = payer_app.invoke(initial_state)
            elapsed = round(time.time() - start_time, 2)
            
            if not result.get("intake_valid"):
                status.update(label=f"Intake Rejected ({elapsed}s)", state="error", expanded=False)
            else:
                status.update(label=f"Audit Complete in {elapsed}s", state="complete", expanded=False)

        # Display Final Determination
        final_text = result.get("final_determination") or result.get("adjudication_draft", "")
        
        if not result.get("intake_valid"):
            st.error(final_text)
        elif "APPROVED" in final_text.upper():
            st.success(final_text)
        else:
            st.warning(final_text)

        # Expandable Audit Trail for Transparency
        with st.expander("📄 View Retrieved Medical Policy Chunks (Hybrid RAG)"):
            st.text(result.get("retrieved_policy", "No policy retrieved (rejected at intake)."))
            
        with st.expander("🛡️ Compliance Critic & Agent Telemetry"):
            st.write(f"**Latency:** {elapsed} seconds")
            st.write(f"**Self-Correction Loops:** {result.get('revision_count', 1) - 1}")
            st.write(f"**Compliance Audit Passed:** {result.get('audit_passed', False)}")
