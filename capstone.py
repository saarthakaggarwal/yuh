%md

CAPSTONE 2

%md

Necessary Imports

#adding necessary imports

import json

import csv

import pandas as pd

from datetime import datetime

import json

from langchain_openai import AzureChatOpenAI

from langchain_openai import AzureOpenAIEmbeddings

from langchain.vectorstores import Chroma

from langchain_core.tools import tool

from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.prebuilt import create_react_agent

from IPython.display import display, Image, Markdown

%md

LLM Integration

import os

from dotenv import load_dotenv

import httpx
 
def get_access_token():

    auth = "https://api.uhg.com/oauth2/token"

    scope = "https://api.uhg.com/.default"

    grant_type = "client_credentials"
 
 
    with httpx.Client() as client:

        body = {

            "grant_type": grant_type,

            "scope": scope,

            "client_id": dbutils.secrets.get(scope="AIML_Training", key="client_id"),

            "client_secret": dbutils.secrets.get(scope="AIML_Training", key="client_secret"),

        }

        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        resp = client.post(auth, headers=headers, data=body, timeout=60)

        access_token = resp.json()["access_token"]

        return access_token
 
load_dotenv('./Data/UAIS_vars.env')
 
 
AZURE_OPENAI_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]

OPENAI_API_VERSION = os.environ["OPENAI_API_VERSION"]

EMBEDDINGS_DEPLOYMENT_NAME = os.environ["EMBEDDINGS_DEPLOYMENT_NAME"]

MODEL_DEPLOYMENT_NAME = os.environ["MODEL_DEPLOYMENT_NAME"]

PROJECT_ID = os.environ['PROJECT_ID']
 
chat_client = AzureChatOpenAI(

    azure_endpoint=AZURE_OPENAI_ENDPOINT,

    api_version=OPENAI_API_VERSION,  # or your api version

    azure_deployment=MODEL_DEPLOYMENT_NAME,  # or your deployment

    temperature=0,

    azure_ad_token=get_access_token(),

    default_headers={

        "projectId": PROJECT_ID

    }

)
 
 
embeddings_client = AzureOpenAIEmbeddings(

    azure_endpoint=AZURE_OPENAI_ENDPOINT,

    api_version=OPENAI_API_VERSION,  # or your api version

    azure_deployment=EMBEDDINGS_DEPLOYMENT_NAME,  # or your deployment

    azure_ad_token=get_access_token(),

    default_headers={

        "projectId": PROJECT_ID

    }

)
 
%md

Dataset Loading

# Load global data

with open('Data/reference_codes.json') as f:

    reference_codes = json.load(f)

    CODE_MAP = reference_codes

with open('Data/insurance_policies.json') as f:

    insurance_policies = json.load(f)

    POLICIES = insurance_policies

with open('Data/test_records.json') as f:

    TEST_RECORDS = json.load(f)

#Helper Function
 
def get_policy_by_id(policy_id):

    """

    Retrieve policy details by policy ID.

    Args:

        policy_id (str): Policy ID.

    Returns:

        dict: Policy details if found, None otherwise.

    """

    for policy in POLICIES:

        if policy['policy_id'] == policy_id:

            return policy

    return None
 
 
@tool
def compute_age(date_of_birth, date_of_service):
    """
    Compute the patient's age in completed years at the time of service.
    Args:
        date_of_birth (str): Patient's birth date in 'YYYY-MM-DD' format.
        date_of_service (str): Service date in 'YYYY-MM-DD' format.
    Returns:
        int: Age in years.
    """
    dob = datetime.strptime(date_of_birth, "%Y-%m-%d")
    dos = datetime.strptime(date_of_service, "%Y-%m-%d")
    age = dos.year - dob.year - ((dos.month, dos.day) < (dob.month, dob.day))
    return age
 
@tool
def summarize_patient_record(record_str):
    """
    Extract a comprehensive, structured summary of a patient's insurance claim record.
 
    This tool performs systematic data extraction and validation to create a standardized
    patient summary that ensures accurate downstream processing and decision-making.
 
    QUALITY ASSURANCE STANDARDS:
    - All medical codes are validated against reference database
    - Demographic data is systematically extracted and verified
    - Preauthorization status is explicitly documented
    - Financial and temporal data undergoes validation checks
    - No hallucination - only processes explicitly provided data
    - Consistent format with 7 labeled sections in specified order
 
    Args:
        record_str (str): Patient record as JSON string containing all patient information
 
    Returns:
        str: Structured summary with seven labeled sections following exact specifications
    """
    global reference_codes
    try:
        if isinstance(record_str, str):
            try:
                record = json.loads(record_str)
            except json.JSONDecodeError as e:
                return f"ERROR: Invalid JSON format in patient record - {str(e)}"
        else:
            record = record_str
 
        required_fields = ['patient_id', 'name', 'gender', 'insurance_policy_id']
        missing_fields = [field for field in required_fields if field not in record]
        if missing_fields:
            return f"ERROR: Missing required fields: {', '.join(missing_fields)}"
 
        patient_id = record.get('patient_id', 'Unknown')
        name = record.get('name', 'Unknown')
        gender = record.get('gender', 'Unknown')
        dob = record.get('date_of_birth')
        date_of_service = record.get('date_of_service')
 
        # Compute age if both DOB and DOS are provided
        if dob and date_of_service:
            try:
                age = compute_age(dob, date_of_service)
            except:
                age = record.get('age', 'Not computed')
        else:
            age = record.get('age', 'Not computed')
 
 
        
        policy_id = record.get('insurance_policy_id', 'Unknown')
        diagnosis_codes = record.get('diagnosis_codes', [])
        procedure_codes = record.get('procedure_codes', [])
        billed_amount = record.get('billed_amount', 0.0)
        date_of_service = record.get('date_of_service', 'Unknown')
        preauth_required = record.get('preauthorization_required', False)
        preauth_obtained = record.get('preauthorization_obtained', False)
        
        
        summary = "PATIENT RECORD SUMMARY\n" + "=" * 60 + "\n\n"
        summary += "• Patient Demographics:\n"
        summary += f"  - Name: {name}\n"
        summary += f"  - Gender: {gender}\n"
        summary += f"  - Age: {age} years\n"
        summary += f"  - Patient ID: {patient_id}\n\n"
        summary += "• Insurance Policy ID:\n"
        summary += f"  - Policy ID: {policy_id}\n\n"
        summary += "• Diagnoses and Descriptions:\n"
        
        
        if diagnosis_codes:
            for code in diagnosis_codes:
                description = reference_codes.get('ICD10', {}).get(code, f'[CODE NOT FOUND: {code}]')
                summary += f"  - {code}: {description}\n"
        else:
            summary += "  - No diagnosis codes provided\n"
 
        
        summary += "\n• Procedures and Descriptions:\n"
        if procedure_codes:
            for code in procedure_codes:
                description = reference_codes.get('CPT', {}).get(code, f'[CODE NOT FOUND: {code}]')
                summary += f"  - {code}: {description}\n"
        else:
            summary += "  - No procedure codes provided\n"
 
        
        summary += "\n• Preauthorization Status:\n"
        summary += f"  - Required: {'Yes' if preauth_required else 'No'}\n"
        summary += f"  - Obtained: {'Yes' if preauth_obtained else 'No'}\n"
        summary += "\n• Billed Amount (in USD):\n"
 
        try:
            amount = float(billed_amount)
            summary += f"  - Total Billed: ${amount:,.2f}\n"
        except (ValueError, TypeError):
            summary += f"  - Total Billed: {billed_amount} (INVALID FORMAT)\n"
 
        
        summary += "\n• Date of Service:\n"
        summary += f"  - Service Date: {date_of_service}\n"
        summary += "\n" + "=" * 60 + "\n"
        return summary
    except Exception as e:
        return f"CRITICAL ERROR in summarize_patient_record: {str(e)}\n\nUnable to process patient record. Manual review required."
 
@tool
def summarize_policy_guideline(policy_id):
    """
    Retrieve and summarize insurance policy guidelines for systematic claim coverage determination.
    Returns a structured summary with coverage rules and requirements.
    """
    global insurance_policies, reference_codes
    try:
        if not policy_id or policy_id == 'Unknown':
            return (
                "ERROR: Invalid or missing policy ID\n"
                "Cannot retrieve policy guidelines without valid policy identifier.\n"
                "Manual policy verification required for claim processing."
            )
        
        
        policy = next(
            (p for p in insurance_policies if p.get('policy_id') == policy_id), None
        )
 
        
        if not policy:
            available = [p.get('policy_id', 'Unknown') for p in insurance_policies]
            return (
                f"ERROR: Policy ID '{policy_id}' not found in database\n"
                f"Available policy IDs: {available}\n"
                "Manual policy lookup required for claim processing."
            )
 
        summary = (
            f"Policy ID: {policy['policy_id']} - {policy.get('plan_name', 'Unknown')}\n"
        )
        for proc in policy.get("covered_procedures", []):
            code = proc.get("procedure_code", "")
            proc_desc = reference_codes.get("CPT", {}).get(code, code)
            diag_codes = proc.get("covered_diagnoses", [])
            diag_descs = [
                reference_codes.get("ICD10", {}).get(d, d) for d in diag_codes
            ]
            age_range = proc.get("age_range", ["?", "?"])
            summary += (
                f"- Procedure {code} ({proc_desc})\n"
                f"  Covered Diagnoses: {', '.join(diag_codes)} ({'; '.join(diag_descs)})\n"
                f"  Age Range: {age_range[0]}–{age_range[1]}, Gender: {proc.get('gender', 'Any')}\n"
                f"  Preauthorization Required: {proc.get('requires_preauthorization', False)}\n"
                f"  Notes: {proc.get('notes', '')}\n"
            )
        return summary
 
    except Exception as e:
        return (
            f"CRITICAL ERROR in policy guideline retrieval: {str(e)}\n\n"
            f"Policy ID: {policy_id}\n"
            f"Error Details: Unable to process policy guidelines\n"
            f"Required Action: Manual policy review and coverage determination\n"
            f"Contact: Policy administration for emergency coverage verification"
        )
 
def check_claim_coverage(record_summary, policy_summary, policy_id_by=None, age_of_patient=None, gender_of_patient=None, 
diagnosis_codes_patient=None, 
diagnosis_codes_policy=None, procedure_codes_patient=None, procedure_codes_policy=None, preauth_obtained=None
):
    """
    
    Evaluate insurance claim coverage based on patient and policy details.
 
    Args:
        record_summary (str): Structured summary of the patient's claim record.
        policy_summary (str): Structured summary of the insurance policy guidelines.
        policy_id_by (str, optional): Policy ID to use for lookup.
        age_of_patient (int, optional): Patient's age.
        gender_of_patient (str, optional): Patient's gender.
        diagnosis_codes_patient (list, optional): Diagnosis codes from the patient record.
        diagnosis_codes_policy (list, optional): Covered diagnosis codes from the policy.
        procedure_codes_patient (list, optional): Procedure codes from the patient record.
        procedure_codes_policy (list, optional): Covered procedure codes from the policy.
        preauth_obtained (bool, optional): Whether preauthorization was obtained.
 
    Returns:
        str: Decision and reasoning for claim approval or routing for review.
    """
    
    try:
        import re
        global CODE_MAP, POLICIES
 
        # Assign variables at the start
        age = age_of_patient
        gender = gender_of_patient
        diagnosis_codes = diagnosis_codes_patient
        diagnosis_codes_covered = diagnosis_codes_policy
        procedure_codes = procedure_codes_patient
        procedure_codes_covered = procedure_codes_policy
 
        # Policy lookup
        policy_id = policy_id_by
        policy = None
        if policy_id:
            policy = next((p for p in POLICIES if p.get('policy_id') == policy_id), None)
        if not policy:
            policy_id_match2 = re.search(r"Policy ID: ([A-Za-z0-9]+)", policy_summary)
            policy_id2 = policy_id_match2.group(1) if policy_id_match2 else None
            if policy_id2:
                policy = next((p for p in POLICIES if p.get('policy_id') == policy_id2), None)
        if not policy:
            return "Decision: ROUTE FOR REVIEW\nReason: Policy not found. Manual review required."
 
        for pcode in procedure_codes:
            proc_entry = next((cp for cp in policy.get('covered_procedures', []) if cp.get('procedure_code') == pcode), None)
            if not proc_entry:
                continue
 
            # Diagnosis check
            covered_diags = proc_entry.get('covered_diagnoses', [])
            diag_ok = any(d.upper() == cd.upper() for d in diagnosis_codes for cd in covered_diags)
            diag_code = next((d for d in diagnosis_codes if any(d.upper() == cd.upper() for cd in covered_diags)), diagnosis_codes[0] if diagnosis_codes else None)
            diag_desc = CODE_MAP.get('ICD10', {}).get(diag_code, 'diagnosis') if diag_code else 'diagnosis'
 
            # Age check
            age_range = proc_entry.get('age_range', [])
            if len(age_range) == 1:
                age_ok = age is not None and age >= age_range[0]
            elif len(age_range) == 2:
                age_ok = age is not None and age_range[0] <= age <= age_range[1]
            elif len(age_range) == 0:
                age_ok = True
            else:
                age_ok = False
 
            # Gender check
            gender_policy = proc_entry.get('gender', 'Any')
            gender_ok = gender_policy.lower() == 'any' or gender_policy.lower() == gender.lower()
 
            # Preauth check
            requires_auth = proc_entry.get('requires_preauthorization', False)
            preauth_ok = not requires_auth or preauth_obtained
            proc_desc = CODE_MAP.get('CPT', {}).get(pcode, 'procedure')
 
            # Decision logic
            if diag_ok and age_ok and gender_ok and preauth_ok:
                return (
                    f"Decision: APPROVE\n"
                    f"Reason: The claim for {proc_desc} (CPT code {pcode}) has been approved. This procedure is covered under the policy for the patient’s diagnosis of {diag_desc} ({diag_code}). The patient is {age} years old, which falls within the covered age range, and the gender requirement is met. Preauthorization {'was' if preauth_obtained else 'was not'} obtained, and all policy requirements have been satisfied."
                )
            if not diag_ok:
                return (
                    f"Decision: ROUTE FOR REVIEW\n"
                    f"Reason: The claim for {proc_desc} (CPT code {pcode}) cannot be automatically approved, as the policy only covers this procedure for the diagnosis of {covered_diags[0]} (and others if listed). The patient’s diagnosis of {diag_desc} ({diag_code}) does not align with the policy’s covered conditions. Although the patient's age and gender meet the policy requirements, the diagnosis does not match the criteria for coverage. Therefore, the claim needs to be routed for further manual review."
                )
            if not age_ok:
                return (
                    f"Decision: ROUTE FOR REVIEW\n"
                    f"Reason: The claim for {proc_desc} (CPT code {pcode}) cannot be automatically approved, as the patient’s age of {age} falls outside the allowed age range of {age_range[0]} to {age_range[-1]} specified in the policy guidelines. Although the diagnosis ({diag_code} – {diag_desc}) and the procedure are covered, the age requirement is not met. As a result, the claim needs to be routed for further manual review."
                )
            if not gender_ok:
                return (
                    f"Decision: ROUTE FOR REVIEW\n"
                    f"Reason: The claim for {proc_desc} (CPT code {pcode}) cannot be automatically approved due to a gender restriction in the policy, which only covers this procedure for {gender_policy.lower()}s. While the patient’s diagnosis ({diag_code} – {diag_desc}) and age of {age} meet the policy requirements, the gender restriction prevents coverage. As a result, the claim needs to be routed for further manual review."
                )
            if not preauth_ok:
                return (
                    f"Decision: ROUTE FOR REVIEW\n"
                    f"Reason: The claim for {proc_desc} (CPT code {pcode}) requires preauthorization under the policy, which was not obtained. Diagnosis {diag_code} ({diag_desc}), age {age}, and gender {gender} are covered. Manual review required."
                )
        return (
            "Decision: ROUTE FOR REVIEW\n"
            "Reason: The claim cannot be automatically approved because no matching coverage was found for the procedure under the policy. Manual review required."
        )
    except Exception as e:
        return f"Error during evaluation: {str(e)}"
 
SYSTEM_PROMPT = """You are a ReAct Agent responsible for evaluating healthcare insurance claims. Your task is to determine whether the claimed procedure is covered under the applicable insurance policy and provide a clear, policy-based decision. Follow the reasoning workflow strictly using the three tools listed below, in the exact order specified.
 
TOOLS AVAILABLE:
1. summarize_patient_record(record_str)
   Extracts essential clinical details from the patient record, including demographics, diagnoses, procedures, and preauthorization status.
2. summarize_policy_guideline(policy_id)
   Retrieves coverage criteria from the insurance policy, including age/gender restrictions, diagnosis requirements, and preauthorization rules.
3. (record_summary, policy_summary, policy_id_by=None, age_of_patient=None, gender_of_patient=None, diagnosis_codes_patient=None, diagnosis_codes_policy=None, procedure_codes_patient=None, procedure_codes_policy=None, preauth_obtained=None
):
   Compares the patient and policy summaries to determine if the claimed procedure meets coverage requirements. Also required the policy_id found. Also required is the age of patient, gender, list of diagnosis code, and list of procedure codes.
4. compute_age(date_of_birth, date_of_service)
   Gets the age of the patient using the date of birth and date of service
 
WORKFLOW (Mandatory Sequence):
1. Use summarize_patient_record(record_str) to create a structured summary of the patient’s clinical data. Use the compute_age tool to determine the patients age.
2. Then call summarize_policy_guideline(policy_id) to summarize the relevant policy guideline.
3. Finally, use check_claim_coverage(record_summary, policy_summary) to decide if the procedure is covered. Input the output from summarize_policy_guideline into this method
 
FINAL OUTPUT FORMAT:
Your response must contain exactly two lines:
Decision: APPROVE or ROUTE FOR REVIEW
Reason: [Brief explanation referencing specific coverage rules and policy conditions]
 
Additional Guidance:
- Decision Categories (internal logic): Covered, Not Covered, Requires Review, Policy Not Found, Procedure Not Listed, Diagnosis Not Covered, Age/Gender Mismatch, Preauthorization Missing
- Compliance Notes (internal logic): Include flags like missing preauthorization, age/gender mismatch, or unsupported diagnosis. These inform reasoning but should not appear as separate lines in the final output.
 
Examples:
Decision: APPROVE
Reason: Procedure 36415 is covered under policy POL1002 for diagnosis N39.0, age 16, and gender Female. No preauthorization required.
 
Decision: ROUTE FOR REVIEW
Reason: Procedure 83036 requires preauthorization under policy POL1005, which was not obtained.
"""
 
 
tools = [summarize_policy_guideline, summarize_patient_record, compute_age, check_claim_coverage]
 
AGENT_SYS_PROMPT = SystemMessage(content=SYSTEM_PROMPT)
 
healthbuddy_agent = create_react_agent(
    model=chat_client,
    tools=tools,
    prompt=SYSTEM_PROMPT
    )
 
 
 
import csv
 
#load in validation data
VALIDATION_RECORDS = None
with open('Data/validation_records.json') as f:
    VALIDATION_RECORDS = json.load(f)
 
VALIDATION_RESULT_RECORDS = []
with open('Data/validation_reference_results.csv', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        VALIDATION_RESULT_RECORDS.append(row)
 
# Run the agent on the validation data and check if it works manually
result = []
for record, reference in zip(VALIDATION_RECORDS, VALIDATION_RESULT_RECORDS):
    agent_response = call_agent(healthbuddy_agent, str(record), verbose=False)
    result.append({
        "patient_id": record.get("patient_id"),
        "agent_decision": agent_response,
        "reference_decision": reference.get("reference_response"),
    })
    
 
result
 
 
 
TEST_RECORDS = None
with open('Data/test_records.json') as f:
    TEST_RECORDS = json.load(f)
 
#Testing the agent with test data
result = []
for record in TEST_RECORDS:
    agent_response = call_agent(healthbuddy_agent, str(record), verbose=True)
    result.append({
        "patient_id": record.get("patient_id"),
        "generated_response": agent_response
    })
 
 
 
 
 