import os
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from payer_tools import validate_icd10_code, validate_provider_npi, retrieve_medical_policy
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

# Automatically use free Groq cloud API if deployed, otherwise 100% local Ollama
if os.getenv("GROQ_API_KEY"):
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
else:
    llm = ChatOllama(model="qwen2.5:3b", temperature=0)




class PayerState(TypedDict):
    patient_note: str
    icd10_code: str
    cpt_code: str
    provider_npi: str
    intake_valid: bool
    intake_errors: str
    retrieved_policy: str
    adjudication_draft: str
    audit_passed: bool
    audit_feedback: str
    revision_count: int
    final_determination: str

# Node 1: Deterministic Intake & Code Validation
def intake_validation_node(state: PayerState):
    icd_res = validate_icd10_code(state["icd10_code"])
    npi_res = validate_provider_npi(state["provider_npi"])
    
    errors = []
    if not icd_res.get("valid"):
        errors.append(f"Invalid ICD-10 ({state['icd10_code']}): {icd_res.get('reason')}")
    if not npi_res.get("valid"):
        errors.append(f"Invalid/Inactive NPI ({state['provider_npi']}): {npi_res.get('reason')}")
        
    if errors:
        return {
            "intake_valid": False,
            "intake_errors": "; ".join(errors),
            "final_determination": f"INTAKE REJECTED: {'; '.join(errors)}"
        }
    return {"intake_valid": True, "intake_errors": ""}

# Node 2: Local Hybrid RAG Policy Retrieval
def policy_retrieval_node(state: PayerState):
    search_query = f"Medical necessity coverage criteria for CPT {state['cpt_code']} and diagnosis {state['icd10_code']}"
    policy_text = retrieve_medical_policy(search_query)
    return {"retrieved_policy": policy_text}

# Node 3: Medical Necessity Adjudication Engine (Binary Grounded Output)
from pydantic import BaseModel, Field

class ClinicalCriteriaAssessment(BaseModel):
    conservative_therapy_6wks_met: bool = Field(
        description="True ONLY if the clinical note explicitly documents >= 6 weeks of conservative therapy (e.g., 6+ weeks or 8 weeks of physical therapy, NSAIDs, or structured home exercise)."
    )
    red_flag_symptoms_met: bool = Field(
        description="True ONLY if the clinical note explicitly mentions red flag symptoms: cauda equina syndrome, saddle anesthesia, urinary retention, progressive neurological deficit, suspected spinal infection, or history of cancer/malignancy."
    )
    evidence_summary: str = Field(
        description="Brief 1-2 sentence clinical summary explaining which criteria were met or not met based on the note."
    )
    policy_citation: str = Field(
        description="Exact Policy ID and Section from the retrieved policy (e.g., LCD L34220, Section 1)."
    )

structured_llm = llm.with_structured_output(ClinicalCriteriaAssessment)

# Node 3: Hybrid Neuro-Symbolic Adjudication (LLM Extraction + Deterministic Payer Logic)
def adjudication_node(state: PayerState):
    prompt = f"""Extract clinical criteria strictly from the Clinical Note below against the Retrieved Medical Policy.
Do not assume facts not written in the note.

CLINICAL NOTE:
{state['patient_note']}

RETRIEVED MEDICAL POLICY:
{state['retrieved_policy']}
"""
    assessment = structured_llm.invoke([HumanMessage(content=prompt)])
    
    # Deterministic Payer Business Rule (100% reliable OR-logic)
    is_approved = assessment.conservative_therapy_6wks_met or assessment.red_flag_symptoms_met
    decision = "APPROVED" if is_approved else "DENIED"
    
    formatted_memo = (
        f"DECISION: {decision}\n"
        f"CRITERIA EVALUATION:\n"
        f"- Criterion 1 (Conservative Therapy >= 6 weeks): {'Met' if assessment.conservative_therapy_6wks_met else 'Not Met'}\n"
        f"- Criterion 2 (Red Flag Symptoms): {'Met' if assessment.red_flag_symptoms_met else 'Not Met'}\n"
        f"POLICY CITATION: {assessment.policy_citation}\n"
        f"RATIONALE: {assessment.evidence_summary}"
    )
    
    return {
        "adjudication_draft": formatted_memo,
        "revision_count": state.get("revision_count", 0) + 1
    }

# Node 4: Regulatory & Citation Compliance Critic
def compliance_critic_node(state: PayerState):
    prompt = f"""You are a Healthcare Compliance Auditor.
Verify ONLY two things in the Adjudication Draft below:
1. Does it state a clear DECISION (APPROVED or DENIED)?
2. Does it cite the Policy ID/Section (e.g., LCD L34220, Section 1) from the Retrieved Policy?

RETRIEVED POLICY:
{state['retrieved_policy']}

ADJUDICATION DRAFT:
{state['adjudication_draft']}

If both are present, respond ONLY with 'PASS: Verified'. Otherwise respond with 'FAIL:' and what is missing.
"""
    audit_res = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    passed = audit_res.upper().startswith("PASS")
    
    return {
        "audit_passed": passed,
        "audit_feedback": "" if passed else audit_res,
        "final_determination": state["adjudication_draft"] if passed else ""
    }

# Routing Functions
def route_after_intake(state: PayerState) -> Literal["retrieve_policy", END]:
    return "retrieve_policy" if state["intake_valid"] else END

def route_after_audit(state: PayerState) -> Literal["adjudicate", END]:
    if state["audit_passed"] or state["revision_count"] >= 1:
        return END
    return "adjudicate"

# Build Graph
workflow = StateGraph(PayerState)
workflow.add_node("intake_validation", intake_validation_node)
workflow.add_node("retrieve_policy", policy_retrieval_node)
workflow.add_node("adjudicate", adjudication_node)
workflow.add_node("compliance_critic", compliance_critic_node)

workflow.add_edge(START, "intake_validation")
workflow.add_conditional_edges("intake_validation", route_after_intake)
workflow.add_edge("retrieve_policy", "adjudicate")
workflow.add_edge("adjudicate", "compliance_critic")
workflow.add_conditional_edges("compliance_critic", route_after_audit)

payer_app = workflow.compile()

# Standalone CLI Test Run
if __name__ == "__main__":
    test_case = {
        "patient_note": "45yo male with acute low back pain for 2 weeks after lifting boxes. No numbness, weakness, bowel/bladder changes, or cancer history. Prescribed ibuprofen today; requesting Lumbar Spine MRI.",
        "icd10_code": "M54.50",
        "cpt_code": "72148",
        "provider_npi": "1679576722",
        "revision_count": 0
    }
    
    print("Running Prior Authorization Audit...")
    result = payer_app.invoke(test_case)
    print("\n=== FINAL AUDIT-READY DETERMINATION ===\n")
    print(result.get("final_determination") or result.get("adjudication_draft"))
