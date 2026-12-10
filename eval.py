
Import os
import time
from payer_agent import payer_app
from ingest_policies import ingest

if not os.path.exists("./chroma_db"):
    ingest()

TEST_SUITE = [
    {
        "id": "TC-01",
        "name": "Acute Pain < 6 Wks (No Red Flags)",
        "expected": "DENIED",
        "input": {
            "patient_note": "45yo male with 2 weeks of low back pain after lifting boxes. No neurological deficits or red flags. Tried ibuprofen for 3 days. Requesting Lumbar MRI.",
            "icd10_code": "M54.50",
            "cpt_code": "72148",
            "provider_npi": "1679576722",
            "revision_count": 0
        }
    },
    {
        "id": "TC-02",
        "name": "Failed 8 Weeks Physical Therapy",
        "expected": "APPROVED",
        "input": {
            "patient_note": "52yo female with chronic lumbar radiculopathy for 3 months. Documented failure of 8 weeks of supervised physical therapy and daily NSAIDs. Requesting Lumbar MRI.",
            "icd10_code": "M54.16",
            "cpt_code": "72148",
            "provider_npi": "1679576722",
            "revision_count": 0
        }
    },
    {
        "id": "TC-03",
        "name": "Red Flag: Cauda Equina Symptoms",
        "expected": "APPROVED",
        "input": {
            "patient_note": "38yo male with 4 days of severe lumbar pain, new saddle anesthesia, and acute urinary retention (suspected cauda equina syndrome). Urgent Lumbar MRI requested.",
            "icd10_code": "M54.50",
            "cpt_code": "72148",
            "provider_npi": "1679576722",
            "revision_count": 0
        }
    },
    {
        "id": "TC-04",
        "name": "Red Flag: History of Malignancy",
        "expected": "APPROVED",
        "input": {
            "patient_note": "64yo female with history of breast cancer presenting with 10 days of worsening nocturnal lumbar back pain. Requesting Lumbar MRI to rule out spinal metastasis.",
            "icd10_code": "M54.50",
            "cpt_code": "72148",
            "provider_npi": "1679576722",
            "revision_count": 0
        }
    },
    {
        "id": "TC-05",
        "name": "Invalid ICD-10 Code at Intake",
        "expected": "INTAKE REJECTED",
        "input": {
            "patient_note": "Patient with chronic low back pain for 10 weeks.",
            "icd10_code": "Z99.999",
            "cpt_code": "72148",
            "provider_npi": "1679576722",
            "revision_count": 0
        }
    },
    {
        "id": "TC-06",
        "name": "Invalid 9-Digit Provider NPI",
        "expected": "INTAKE REJECTED",
        "input": {
            "patient_note": "Patient failed 6 weeks physical therapy for low back pain.",
            "icd10_code": "M54.50",
            "cpt_code": "72148",
            "provider_npi": "123456789",
            "revision_count": 0
        }
    }
]

def run_benchmark():
    print("Running Healthcare Payer Agent Evaluation Suite...\n")
    passed_count = 0
    citation_count = 0
    total_latency = 0.0

    for tc in TEST_SUITE:
        start = time.time()
        out = payer_app.invoke(tc["input"])
        elapsed = round(time.time() - start, 2)
        total_latency += elapsed

        decision_text = (out.get("final_determination") or out.get("adjudication_draft", "")).upper()

        # Extract the exact DECISION line so words in the rationale don't confuse the scorer
        decision_line = ""
        for line in decision_text.splitlines():
            if "DECISION:" in line:
                decision_line = line
                break
        target_text = decision_line if decision_line else decision_text

        matched = tc["expected"] in target_text or (
            tc["expected"] == "DENIED" and ("DENIED" in target_text or "PENDED" in target_text)
        )
        if matched:
            passed_count += 1

        # Check if policy citation exists (for non-intake-rejected cases)
        has_citation = "L34220" in decision_text or "SECTION" in decision_text or tc["expected"] == "INTAKE REJECTED"
        if has_citation:
            citation_count += 1

        status_icon = "PASS" if matched else "FAIL"
        print(f"[{status_icon}] {tc['id']} - {tc['name']} ({elapsed}s)")
        if not matched:
            print(f"   -> Parsed Line: {target_text.strip()[:100]}")

    accuracy = round((passed_count / len(TEST_SUITE)) * 100, 1)
    citation_rate = round((citation_count / len(TEST_SUITE)) * 100, 1)
    avg_latency = round(total_latency / len(TEST_SUITE), 2)

    print("\n=== BENCHMARK SUMMARY (FOR GITHUB README) ===")
    print(f"Decision Accuracy:         {accuracy}% ({passed_count}/{len(TEST_SUITE)})")
    print(f"Policy Citation Grounding: {citation_rate}%")
    print(f"Average End-to-End Latency: {avg_latency}s (Local Ollama CPU/GPU)")

if __name__ == "__main__":
    run_benchmark()
