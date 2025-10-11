#!/usr/bin/env python3
"""
Vector-based Agentic AI system for extracting different categories from protocol documents.
Combines the power of vector search with specialist agents for efficient extraction.
"""

import json
import os
import re
import sys
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# Import parent directory modules
sys.path.append('..')
from config import OPENAI_API_KEY, EXTRACTION_MODEL
from vector_database import VectorDatabase
from document_processor import DocumentProcessor


class ExtractionCategory(Enum):
    """Categories for protocol document extraction."""
    DEMOGRAPHICS = "demographics"
    ADVERSE_EVENTS = "adverse_events"
    EFFICACY_ENDPOINTS = "efficacy_endpoints"
    INCLUSION_CRITERIA = "inclusion_criteria"
    EXCLUSION_CRITERIA = "exclusion_criteria"
    STUDY_DESIGN = "study_design"
    DOSING_REGIMEN = "dosing_regimen"
    SAFETY_MONITORING = "safety_monitoring"
    STATISTICAL_ANALYSIS = "statistical_analysis"
    VITAL_SIGNS = "vital_signs"
    CONCOMITANT_MEDICATIONS = "concomitant_medications"
    MEDICAL_HISTORY = "medical_history"
    LABORATORY_TESTS = "laboratory_tests"
    PHARMACOKINETICS = "pharmacokinetics"
    ECG = "ecg"


class AdverseEventsAgent:
    """Generic Q&A-based agent focused on Adverse Events policy and collection rules."""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model=EXTRACTION_MODEL,
            temperature=0.2,
            max_tokens=900
        )
        # A compact, generic set of questions (what/when/which/how) without hardcoded subfields
        self.generic_questions = [
            {
                "id": "how_are_aes_reported",
                "question": "How are adverse events reported (workflow, forms, timing, responsible roles)?",
                "search_queries": [
                    "adverse event reporting workflow process forms timeline",
                    "AE reporting procedures investigator responsibilities"
                ]
            },
            {
                "id": "what_is_ae_definition",
                "question": "What is the study-specific definition and scope of an Adverse Event (AE)?",
                "search_queries": [
                    "adverse event definition AE definition scope",
                    "safety events definition toxicity definition"
                ]
            },
            {
                "id": "what_aes_are_considered",
                "question": "What adverse events are considered in this study (types, exclusions, unsolicited vs prespecified)?",
                "search_queries": [
                    "types of adverse events considered unsolicited prespecified",
                    "inclusion of efficacy-related events non-serious AEs"
                ]
            },
            {
                "id": "which_identifiers_required_for_ae_form",
                "question": "Which identifiers must be captured on the AE form (e.g., STUDYID, SITEID, SUBJID)?",
                "search_queries": [
                    "STUDYID SITEID SUBJID identifiers required AE form",
                    "subject identifier site identifier study identifier adverse events"
                ]
            },
            {
                "id": "is_any_ae_indicator_used",
                "question": "Is an 'Any Adverse Event' indicator (AEYN) required and how is it recorded?",
                "search_queries": [
                    "AEYN any adverse event indicator collection rule",
                    "adverse event yes no indicator whether any events occurred"
                ]
            },
            {
                "id": "are_categories_or_subcategories_used",
                "question": "Are AE categories or subcategories used (AECAT/AESCAT), and how are they defined?",
                "search_queries": [
                    "AECAT AESCAT categories subcategories adverse event categorization",
                    "sponsor defined categories for adverse events"
                ]
            },
            {
                "id": "is_sponsor_record_id_required",
                "question": "Is a sponsor-defined record identifier (AESPID) required, and for what purpose?",
                "search_queries": [
                    "AESPID sponsor-defined record identifier linking records",
                    "sponsor record id adverse event form"
                ]
            },
            {
                "id": "how_to_collect_reported_term_and_code",
                "question": "How should the reported AE term (AETERM) be collected, and how is it coded (e.g., to AEDECOD)?",
                "search_queries": [
                    "AETERM reported term coding AEDECOD MedDRA",
                    "reported term collection guidance adverse event term"
                ]
            },
            {
                "id": "when_are_aes_collected",
                "question": "When are AEs collected (start and end of collection window, including follow-up)?",
                "search_queries": [
                    "AE collection period timeframe reporting window follow-up",
                    "from consent to X days post treatment AE timeframe"
                ]
            },
            {
                "id": "whom_to_report_aes",
                "question": "To whom should adverse events be reported (contacts, roles, escalation)?",
                "search_queries": [
                    "SAE reporting contact safety contact investigator to notify",
                    "report AEs to sponsor CRO medical monitor contact"
                ]
            },
            {
                "id": "which_sae_criteria_apply",
                "question": "Which seriousness criteria define SAEs for this study?",
                "search_queries": [
                    "serious adverse event SAE criteria death hospitalization life-threatening disability congenital anomaly intervention overdose cancer",
                    "AESER AESDTH AESHOSP AESLIFE AESDISAB AESCONG AESINTV AESMIE AESCAN AESOD"
                ]
            },
            {
                "id": "intensity_severity_of_ae",
                "question": "What is the intensity/severity grading for AEs (e.g., CTCAE) and how is it interpreted?",
                "search_queries": [
                    "severity grade toxicity grading CTCAE AESEV AETOXGR",
                    "grading scale CTCAE version severity definitions"
                ]
            },
            {
                "id": "which_coding_dictionary",
                "question": "Which coding dictionary and version are used for AE coding?",
                "search_queries": [
                    "MedDRA coding dictionary version adverse event coding",
                    "coding dictionary AEDECOD MedDRA version"
                ]
            },
            {
                "id": "how_to_handle_prespecified_vs_spontaneous",
                "question": "How should prespecified versus spontaneous AEs be handled and reported?",
                "search_queries": [
                    "prespecified AE AEOCCUR AEPRESP occurrence guidance",
                    "prespecified versus spontaneous adverse events reporting"
                ]
            },
            {
                "id": "how_to_capture_timing",
                "question": "How should AE start/end date and time and ongoing status be captured?",
                "search_queries": [
                    "start end date time AESTDAT AEENDAT AESTTIM AEENDTIM AEONGO ongoing",
                    "time of onset time of resolution AE timing capture"
                ]
            },
            {
                "id": "which_anatomical_qualifiers",
                "question": "Which anatomical qualifiers should be captured (location, laterality, directionality, portion/total)?",
                "search_queries": [
                    "AELOC AELAT AEDIR AEPORTOT anatomical qualifiers for adverse events",
                    "location laterality direction portion total AE recording"
                ]
            },
            {
                "id": "which_actions_outcomes",
                "question": "Which actions and outcomes should be captured for AEs (treatment changes, outcomes, discontinuations)?",
                "search_queries": [
                    "actions taken AEACN AEACNDEV AEACNNOYN AEACNOTH",
                    "outcome AEOUT discontinuation due to AE AEDIS"
                ]
            },
            {
                "id": "relationship_to_study_medication",
                "question": "How should relationships to study and non-study treatments be assessed and recorded?",
                "search_queries": [
                    "relationship to study treatment AEREL nonstudy AERELNST AERLNSYN",
                    "causality assessment adverse events guidance"
                ]
            },
            {
                "id": "which_aesi",
                "question": "Which Adverse Events of Special Interest (AESI) apply, if any?",
                "search_queries": [
                    "adverse event of special interest AESI list",
                    "special interest events safety monitoring"
                ]
            },
            {
                "id": "what_are_saes",
                "question": "What are Serious Adverse Events (SAEs) in this study? Provide the full definition and inclusions/exclusions.",
                "search_queries": [
                    "definition of serious adverse event full criteria",
                    "SAE definition hospitalization life-threatening death disability congenital anomaly"
                ]
            },
            {
                "id": "how_to_report_saes",
                "question": "How should Serious Adverse Events be handled and reported (process, timelines, contacts, follow-up)?",
                "search_queries": [
                    "SAE reporting process immediate reporting timelines 24 hours 7 days",
                    "serious adverse event report procedure contact details"
                ]
            }
        ]

    def _create_qna_prompt(self, context: str, question: str) -> str:
        prompt = f"""You are assisting with clinical trial protocol interpretation.
Question: {question}

Using ONLY the CONTEXT below, provide a detailed, long-form answer. Include key rules, definitions, timelines, responsible roles, and any exceptions. Prefer quoting short phrases and include citations to sections/pages when identifiable. If not specified, state explicitly what is not specified.

CONTEXT:
{context[:2500]}

CRITICAL:
1. Provide a comprehensive answer (multiple sentences, bullets allowed) with clear structure.
2. Return STRICT JSON only, no markdown outside JSON.
3. JSON must include: answer (string, can be long), confidence (0.0-1.0), rationale (brief), sources (array of short quoted snippets or section/page identifiers).

Required JSON format:
{{"answer": "", "confidence": 0.0, "rationale": "", "sources": []}}
"""
        return prompt

    def _parse_json(self, raw: str) -> Dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1))
                except json.JSONDecodeError:
                    pass
            m2 = re.search(r'\{.*\}', raw, re.DOTALL)
            if m2:
                try:
                    return json.loads(m2.group(0))
                except json.JSONDecodeError:
                    pass
        return {"answer": "not specified", "confidence": 0.0, "rationale": "parse_error", "sources": []}

    def extract_from_vector_db(self, vector_db: 'VectorDatabase') -> 'ExtractionResult':
        qa_results: List[Dict[str, Any]] = []
        confidences: List[float] = []

        for q in self.generic_questions:
            context = vector_db.get_relevant_context(q["search_queries"], max_chunks_per_query=4, similarity_threshold=0.15)
            if not context.strip():
                qa_results.append({
                    "id": q["id"],
                    "question": q["question"],
                    "answer": "not specified",
                    "confidence": 0.0,
                    "rationale": "no_relevant_context",
                    "sources": []
                })
                continue

            prompt = self._create_qna_prompt(context, q["question"])
            try:
                response = self.llm.invoke([HumanMessage(content=prompt)])
                data = self._parse_json(response.content.strip())
                ans = {
                    "id": q["id"],
                    "question": q["question"],
                    "answer": data.get("answer", "not specified"),
                    "confidence": float(data.get("confidence", 0.0) or 0.0),
                    "rationale": data.get("rationale", ""),
                    "sources": data.get("sources", []) or []
                }
                confidences.append(ans["confidence"])
                qa_results.append(ans)
            except Exception as e:
                qa_results.append({
                    "id": q["id"],
                    "question": q["question"],
                    "answer": "not specified",
                    "confidence": 0.0,
                    "rationale": f"llm_error: {str(e)}",
                    "sources": []
                })

        overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
        fields: Dict[str, Any] = {"qa": qa_results}
        return ExtractionResult(
            category=ExtractionCategory.ADVERSE_EVENTS,
            fields=fields,
            confidence=overall_conf,
            source_sections=["ae_qna"],
            agent_reasoning="generic_qna_completed"
        )


class ConcomitantMedicationsAgent:
    """Generic Q&A-based agent focused on Concomitant Medications policy and collection rules."""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model=EXTRACTION_MODEL,
            temperature=0.2,
            max_tokens=900
        )
        self.generic_questions = [
            {
                "id": "what_is_conmed_scope",
                "question": "What is the definition and scope of concomitant medications for this study (what counts, inclusions/exclusions)?",
                "search_queries": [
                    "concomitant medications definition scope included excluded",
                    "concomitant therapy allowed prohibited"
                ]
            },
            {
                "id": "prohibited_allowed_medications",
                "question": "Which medications are prohibited or restricted, and which are allowed during the study?",
                "search_queries": [
                    "prohibited medications allowed medications restrictions during study",
                    "concomitant therapy prohibited allowed list"
                ]
            },
            {
                "id": "timing_and_washout",
                "question": "What timing rules and washout periods apply to concomitant medications relative to study treatment?",
                "search_queries": [
                    "washout period required prior medications timing relative to study drug",
                    "medication timing restrictions before after dosing"
                ]
            },
            {
                "id": "drug_interactions",
                "question": "What known or potential drug interactions must be considered and how should they be managed?",
                "search_queries": [
                    "drug interactions concomitant medications interactions management",
                    "CYP interactions QT prolongation contraindicated combinations"
                ]
            },
            {
                "id": "rescue_supportive_medications",
                "question": "Which rescue or supportive medications are permitted and under what conditions?",
                "search_queries": [
                    "rescue medications supportive medications permitted conditions",
                    "allowed supportive care guidance"
                ]
            },
            {
                "id": "documentation_requirements",
                "question": "How should concomitant medications be documented (fields, level of detail, start/stop, indication)?",
                "search_queries": [
                    "documentation requirements concomitant medications start stop dose route indication",
                    "recording instructions concomitant medication eCRF"
                ]
            },
            {
                "id": "changes_reporting",
                "question": "How should changes in concomitant medications be reported (dose changes, discontinuations, reasons)?",
                "search_queries": [
                    "changes reporting dose modification discontinuation reason for change",
                    "record amendments to concomitant meds"
                ]
            },
            {
                "id": "otc_herbal_vaccines",
                "question": "What guidance exists for over-the-counter drugs, herbal supplements, and vaccinations during the study?",
                "search_queries": [
                    "over the counter OTC herbal supplements vaccination guidance",
                    "immunizations vaccine restrictions during study"
                ]
            },
            {
                "id": "pregnancy_contraception_interactions",
                "question": "Are there contraception requirements or pregnancy test implications due to drug interactions?",
                "search_queries": [
                    "contraception requirements drug interactions hormonal contraception efficacy",
                    "pregnancy testing concomitant medication guidance"
                ]
            },
            {
                "id": "ae_related_conmeds",
                "question": "How should concomitant medications taken due to adverse events be captured and linked?",
                "search_queries": [
                    "concomitant treatments due to adverse events capture linkage",
                    "AECONTRT relationship to AE recording"
                ]
            }
        ]
    
    def _create_qna_prompt(self, context: str, question: str) -> str:
        prompt = f"""You are assisting with clinical trial protocol interpretation.
Question: {question}

Using ONLY the CONTEXT below, provide a detailed, long-form answer. Include specific rules, lists, timing, exceptions, and documentation instructions. Prefer quoting short phrases and include citations to sections/pages when identifiable. If not specified, state explicitly what is not specified.

CONTEXT:
{context[:2500]}

CRITICAL:
1. Provide a comprehensive answer (multiple sentences, bullets allowed) with clear structure.
2. Return STRICT JSON only, no markdown outside JSON.
3. JSON must include: answer (string, can be long), confidence (0.0-1.0), rationale (brief), sources (array of short quoted snippets or section/page identifiers).

Required JSON format:
{{"answer": "", "confidence": 0.0, "rationale": "", "sources": []}}
"""
        return prompt

    def _parse_json(self, raw: str) -> Dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1))
                except json.JSONDecodeError:
                    pass
            m2 = re.search(r'\{.*\}', raw, re.DOTALL)
            if m2:
                try:
                    return json.loads(m2.group(0))
                except json.JSONDecodeError:
                    pass
        return {"answer": "not specified", "confidence": 0.0, "rationale": "parse_error", "sources": []}

    def extract_from_vector_db(self, vector_db: 'VectorDatabase') -> 'ExtractionResult':
        qa_results: List[Dict[str, Any]] = []
        confidences: List[float] = []

        for q in self.generic_questions:
            context = vector_db.get_relevant_context(q["search_queries"], max_chunks_per_query=4, similarity_threshold=0.15)
            if not context.strip():
                qa_results.append({
                    "id": q["id"],
                    "question": q["question"],
                    "answer": "not specified",
                    "confidence": 0.0,
                    "rationale": "no_relevant_context",
                    "sources": []
                })
                continue

            prompt = self._create_qna_prompt(context, q["question"])
            try:
                response = self.llm.invoke([HumanMessage(content=prompt)])
                data = self._parse_json(response.content.strip())
                ans = {
                    "id": q["id"],
                    "question": q["question"],
                    "answer": data.get("answer", "not specified"),
                    "confidence": float(data.get("confidence", 0.0) or 0.0),
                    "rationale": data.get("rationale", ""),
                    "sources": data.get("sources", []) or []
                }
                confidences.append(ans["confidence"])
                qa_results.append(ans)
            except Exception as e:
                qa_results.append({
                    "id": q["id"],
                    "question": q["question"],
                    "answer": "not specified",
                    "confidence": 0.0,
                    "rationale": f"llm_error: {str(e)}",
                    "sources": []
                })

        overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
        fields: Dict[str, Any] = {"qa": qa_results}
        return ExtractionResult(
            category=ExtractionCategory.CONCOMITANT_MEDICATIONS,
            fields=fields,
            confidence=overall_conf,
            source_sections=["conmed_qna"],
            agent_reasoning="generic_qna_completed"
        )

@dataclass
class ExtractionResult:
    """Result from category extraction."""
    category: ExtractionCategory
    fields: Dict[str, Any]
    confidence: float
    source_sections: List[str]
    agent_reasoning: str


class VectorSpecialistAgent:
    """Specialist agent that uses vector search for targeted extraction."""
    
    def __init__(self, category: ExtractionCategory):
        self.category = category
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model=EXTRACTION_MODEL,
            temperature=0.2,
            max_tokens=700
        )
        
        # Define extraction schemas
        self.schemas = self._get_extraction_schema()
        
        # Define search queries for this category
        self.search_queries = self._get_search_queries()
    
    def _get_extraction_schema(self) -> Dict[str, str]:
        """Get the extraction schema for this category."""
        
        schemas = {
            ExtractionCategory.DEMOGRAPHICS: {
                "age_range": "Age range or age requirements (e.g., '18-65 years')",
                "gender": "Gender requirements or restrictions",
                "race": "Race requirements or distributions",
                "ethnicity": "Ethnicity requirements or distributions",
                "population_type": "Target population description",
                "sample_size": "Planned enrollment or sample size",
                "health_status": "Required health status or condition"
            },
            ExtractionCategory.EFFICACY_ENDPOINTS: {
                "primary_efficacy_endpoint": "Primary efficacy outcome measure",
                "secondary_endpoints": "Secondary efficacy endpoints",
                "response_criteria": "Criteria for defining clinical response",
                "endpoint_timing": "When efficacy endpoints are assessed",
                "biomarker_endpoints": "Biomarker-related efficacy endpoints"
            },
            ExtractionCategory.INCLUSION_CRITERIA: {
                "disease_requirements": "Disease-specific inclusion criteria",
                "age_requirements": "Age-related inclusion criteria",
                "performance_status": "Performance status requirements",
                "prior_therapy": "Prior therapy requirements",
                "lab_requirements": "Laboratory value requirements"
            },
            ExtractionCategory.EXCLUSION_CRITERIA: {
                "medical_exclusions": "Medical condition exclusions",
                "medication_exclusions": "Prohibited medications or treatments",
                "lab_exclusions": "Laboratory value exclusions",
                "pregnancy_exclusions": "Pregnancy-related exclusions",
                "other_exclusions": "Other exclusion criteria"
            },
            ExtractionCategory.STUDY_DESIGN: {
                "study_type": "Type of study (randomized, open-label, etc.)",
                "randomization": "Randomization approach",
                "blinding": "Blinding strategy",
                "control_group": "Control group description",
                "study_phases": "Study phases or periods"
            },
            ExtractionCategory.DOSING_REGIMEN: {
                "starting_dose": "Initial dose",
                "dose_escalation": "Dose escalation scheme",
                "administration_route": "Route of administration",
                "dosing_frequency": "Dosing frequency and schedule",
                "dose_modifications": "Dose modification criteria"
            },
            ExtractionCategory.SAFETY_MONITORING: {
                "monitoring_frequency": "Frequency of safety assessments",
                "safety_labs": "Laboratory safety monitoring",
                "clinical_assessments": "Clinical safety assessments",
                "imaging_safety": "Safety imaging requirements",
                "monitoring_committee": "Data safety monitoring board"
            },
            ExtractionCategory.STATISTICAL_ANALYSIS: {
                "sample_size": "Planned sample size",
                "power_calculation": "Statistical power calculation",
                "primary_analysis": "Primary analysis method",
                "interim_analysis": "Interim analysis plan",
                "significance_level": "Statistical significance level"
            },
            ExtractionCategory.VITAL_SIGNS: {
                "blood_pressure": "Blood pressure measurements and requirements (e.g., '120/80 mmHg')",
                "pulse": "Pulse/heart rate measurements (e.g., '72 bpm')",
                "temperature": "Body temperature measurements (e.g., '37°C' or '98.6°F')",
                "respiratory_rate": "Respiratory rate measurements (e.g., '16 breaths/min')",
                "oxygen_saturation": "Oxygen saturation/SpO2 measurements (e.g., '95-100%')",
                "weight": "Body weight measurements",
                "height": "Height measurements",
                "bmi": "Body Mass Index requirements or calculations"
            },
            ExtractionCategory.CONCOMITANT_MEDICATIONS: {
                "prohibited_medications": "Medications that are prohibited or restricted during the study",
                "allowed_medications": "Medications that are permitted during the study",
                "medication_restrictions": "Restrictions on timing, dosing, or use of concomitant medications",
                "washout_period": "Required washout period for prior medications",
                "drug_interactions": "Known or potential drug interactions to monitor",
                "rescue_medications": "Allowed rescue or supportive medications",
                "documentation_requirements": "Requirements for documenting concomitant medication use",
                "medication_timing": "Timing restrictions relative to study drug administration"
            },
            ExtractionCategory.MEDICAL_HISTORY: {
                "prior_medical_conditions": "Relevant prior medical conditions or diagnoses",
                "surgical_history": "Required surgical history documentation",
                "prior_therapy": "Previous treatments or therapies relevant to the study",
                "disease_history": "History of the disease under study",
                "family_history": "Family medical history requirements",
                "cancer_history": "Prior cancer history (if applicable)",
                "cardiovascular_history": "Cardiovascular disease history",
                "psychiatric_history": "Psychiatric or neurological history requirements",
                "substance_use": "Substance use history (alcohol, tobacco, drugs, caffeine)"
            },
            ExtractionCategory.LABORATORY_TESTS: {
                "hematology_tests": "Hematology tests required (CBC, differential, etc.)",
                "chemistry_tests": "Blood chemistry tests (electrolytes, liver function, renal function)",
                "coagulation_tests": "Coagulation tests (PT, INR, aPTT, etc.)",
                "urinalysis": "Urinalysis requirements",
                "serology_tests": "Serology/infectious disease testing (HIV, Hepatitis, etc.)",
                "reference_ranges": "Normal reference ranges or abnormal values",
                "test_frequency": "Frequency and timing of laboratory assessments",
                "fasting_requirements": "Fasting or special preparation requirements",
                "sample_handling": "Sample collection, processing, and storage requirements"
            },
            ExtractionCategory.PHARMACOKINETICS: {
                "pk_sampling_schedule": "Pharmacokinetic blood sampling schedule and timepoints",
                "pk_parameters": "PK parameters to be measured (Cmax, AUC, Tmax, half-life, etc.)",
                "sample_collection": "PK sample collection procedures and volumes",
                "sample_processing": "Sample processing and storage requirements",
                "pk_analysis_methods": "Analytical methods for PK analysis",
                "sparse_sampling": "Sparse or population PK sampling strategy",
                "pk_objectives": "Primary and secondary PK objectives",
                "drug_levels": "Target drug concentration levels or thresholds"
            },
            ExtractionCategory.ECG: {
                "ecg_type": "Type of ECG (12-lead, Holter, telemetry, etc.)",
                "ecg_timing": "Timing and frequency of ECG recordings",
                "ecg_parameters": "ECG parameters measured (QT, QTc, QRS, PR interval, heart rate)",
                "qtc_monitoring": "QTc interval monitoring requirements and thresholds",
                "ecg_abnormalities": "Definition of clinically significant ECG abnormalities",
                "triplicate_ecgs": "Requirements for triplicate or repeat ECGs",
                "central_reading": "Central ECG reading or interpretation requirements",
                "ecg_equipment": "ECG equipment specifications or requirements"
            }
            
        }
        
        return schemas.get(self.category, {})
    
    def _get_search_queries(self) -> List[str]:
        """Get search queries for finding relevant chunks for this category."""
        
        query_map = {
            ExtractionCategory.DEMOGRAPHICS: [
                "age range years old",
                "gender male female",
                "population participants subjects enrollment",
                "sample size number patients",
                "demographics characteristics"
            ],
            
            ExtractionCategory.EFFICACY_ENDPOINTS: [
                "primary endpoint efficacy outcome",
                "secondary endpoints outcomes",
                "response criteria RECIST",
                "efficacy assessment timing",
                "biomarker endpoints correlative"
            ],
            ExtractionCategory.INCLUSION_CRITERIA: [
                "inclusion criteria eligible requirements",
                "must have required disease",
                "age inclusion years minimum",
                "performance status ECOG",
                "prior therapy requirements"
            ],
            ExtractionCategory.EXCLUSION_CRITERIA: [
                "exclusion criteria exclude prohibited",
                "contraindications not eligible",
                "medical exclusions conditions",
                "prohibited medications concurrent",
                "pregnancy exclusions women"
            ],
            ExtractionCategory.STUDY_DESIGN: [
                "study design randomized controlled",
                "randomization blinding methodology",
                "placebo control group",
                "trial design phases",
                "study methodology approach"
            ],
            ExtractionCategory.DOSING_REGIMEN: [
                "dose dosing administration schedule",
                "starting dose initial",
                "dose escalation scheme",
                "route administration oral IV",
                "dosing frequency daily weekly"
            ],
            ExtractionCategory.SAFETY_MONITORING: [
                "safety monitoring frequency",
                "laboratory safety assessments",
                "clinical safety evaluations",
                "imaging safety requirements",
                "data safety monitoring board"
            ],
            ExtractionCategory.STATISTICAL_ANALYSIS: [
                "statistical analysis methods",
                "sample size calculation power",
                "primary analysis statistical",
                "interim analysis planned",
                "significance level alpha"
            ],
            ExtractionCategory.VITAL_SIGNS: [
                "vital signs blood pressure pulse",
                "temperature heart rate respiratory",
                "weight height BMI measurements",
                "oxygen saturation SpO2",
                "physiologic vital measurements"
            ],
            ExtractionCategory.CONCOMITANT_MEDICATIONS: [
                "concomitant medications prohibited allowed",
                "concurrent therapy medications drugs",
                "medication restrictions washout period",
                "drug interactions rescue medications",
                "prior medications concomitant use"
            ],
            ExtractionCategory.MEDICAL_HISTORY: [
                "medical history prior conditions",
                "surgical history prior therapy",
                "disease history family history",
                "cardiovascular psychiatric history",
                "cancer history substance use alcohol tobacco caffeine"
            ],
            ExtractionCategory.LABORATORY_TESTS: [
                "laboratory tests CBC hematology chemistry",
                "blood tests liver function renal function",
                "urinalysis coagulation PT INR",
                "serology HIV hepatitis testing",
                "lab frequency reference ranges fasting"
            ],
            ExtractionCategory.PHARMACOKINETICS: [
                "pharmacokinetic PK sampling schedule",
                "Cmax AUC Tmax half-life PK parameters",
                "PK blood samples collection timepoints",
                "drug concentration levels analysis",
                "sparse sampling population PK"
            ],
            ExtractionCategory.ECG: [
                "ECG electrocardiogram 12-lead",
                "QT QTc interval monitoring",
                "ECG timing frequency triplicate",
                "QRS PR interval heart rate",
                "ECG abnormalities central reading"
            ]
            
        }
        
        return query_map.get(self.category, [self.category.value.replace('_', ' ')])
    
    def extract_from_vector_db(self, vector_db: VectorDatabase) -> ExtractionResult:
        """Extract information using vector search for relevant context."""
        
        # Get relevant context using vector search
        search_queries = self.search_queries
        relevant_context = vector_db.get_relevant_context(
            search_queries, 
            max_chunks_per_query=2,
            similarity_threshold=0.25
        )
        
        if not relevant_context.strip():
            return ExtractionResult(
                category=self.category,
                fields={field: None for field in self.schemas.keys()},
                confidence=0.0,
                source_sections=["no_relevant_sections"],
                agent_reasoning="No relevant context found through vector search"
            )
        
        # Create extraction prompt
        prompt = self._create_extraction_prompt(relevant_context)
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            
            # Clean and attempt to parse JSON response
            raw_content = response.content.strip()
            result_data = self._parse_llm_response(raw_content)
            
            return ExtractionResult(
                category=self.category,
                fields=result_data.get("fields", {}),
                confidence=result_data.get("confidence", 0.5),
                source_sections=result_data.get("source_sections", []),
                agent_reasoning=result_data.get("reasoning", "")
            )
            
        except Exception as e:
            return ExtractionResult(
                category=self.category,
                fields={field: None for field in self.schemas.keys()},
                confidence=0.0,
                source_sections=["extraction_error"],
                agent_reasoning=f"Extraction failed: {str(e)}"
            )
    
    def _parse_llm_response(self, raw_content: str) -> Dict[str, Any]:
        """Parse LLM response with robust error handling for malformed JSON."""
        
        try:
            # First, try direct JSON parsing
            return json.loads(raw_content)
        except json.JSONDecodeError as e:
            
            # Try to extract JSON from response if it's wrapped in markdown
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_content, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # Try to find JSON block without markdown
            json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    pass
            
            # Try to repair common JSON issues
            repaired_content = self._repair_json(raw_content)
            try:
                return json.loads(repaired_content)
            except json.JSONDecodeError as repair_error:
                pass
            
            # Try one more approach: rebuild JSON from scratch if we can extract field values
            try:
                rebuilt_json = self._rebuild_json_from_text(raw_content)
                if rebuilt_json:
                    return rebuilt_json
            except Exception as rebuild_error:
                pass
            return {
                "fields": {field: None for field in self.schemas.keys()},
                "confidence": 0.0,
                "reasoning": f"Failed to parse LLM response. Raw content: {raw_content[:200]}...",
                "source_sections": ["parsing_error"]
            }
    
    def _repair_json(self, content: str) -> str:
        """Attempt to repair common JSON formatting issues."""
        original_content = content
        
        # Remove any text before the first {
        start_idx = content.find('{')
        if start_idx > 0:
            content = content[start_idx:]
        
        # Remove any text after the last }
        end_idx = content.rfind('}')
        if end_idx > 0:
            content = content[:end_idx + 1]
        
        content = re.sub(r'"\s*\n\s*([^"]*)', r'"\1', content)
        
        content = re.sub(r'\$\s*=\s*\$', ' = ', content)
        content = re.sub(r'\$\s*([+\-*/=<>]+)\s*\$', r' \1 ', content)
        content = re.sub(r'\$([^$]*?)\\([a-zA-Z%]+)([^$]*?)\$', lambda m: f'${m.group(1)}{self._convert_latex_symbol(m.group(2))}{m.group(3)}$', content)
        
        content = re.sub(r'\\\%', r'%', content)
        content = re.sub(r'\\pm', r'±', content)
        content = re.sub(r'\\times', r'×', content)
        content = re.sub(r'\\leq', r'≤', content)
        content = re.sub(r'\\geq', r'≥', content)
        content = re.sub(r'\\([^"\\nrt/bfu])', r'\1', content)
        
        content = content.replace('\\"', '"')
        content = content.replace('\\n', ' ')
        content = content.replace('\n', ' ')
        
        content = re.sub(r'\s+', ' ', content)
        content = re.sub(r',\s*}', '}', content)
        content = re.sub(r',\s*]', ']', content)
        
        quote_count = 0
        in_string = False
        i = 0
        result = ""
        
        while i < len(content):
            char = content[i]
            if char == '"':
                if i > 0 and content[i-1] == '\\':
                    result += char
                else:
                    quote_count += 1
                    in_string = not in_string
                    result += char
            elif char == '\\' and i + 1 < len(content) and content[i + 1] == '"':
                result += char
            else:
                result += char
            i += 1
        
        if quote_count % 2 != 0:
            result += '"'
        
        if result.count('{') > result.count('}'):
            result += '}' * (result.count('{') - result.count('}'))
        
        if result.count('[') > result.count(']'):
            result += ']' * (result.count('[') - result.count(']'))
        
        return result
    
    def _convert_latex_symbol(self, latex_cmd: str) -> str:
        """Convert LaTeX commands to Unicode symbols."""
        latex_to_unicode = {
            '%': '%',
            'pm': '±',
            'times': '×',
            'leq': '≤',
            'geq': '≥',
            'le': '≤',
            'ge': '≥',
            'lt': '<',
            'gt': '>',
            'neq': '≠',
            'approx': '≈',
            'equiv': '≡',
            'propto': '∝',
            'infty': '∞',
            'alpha': 'α',
            'beta': 'β',
            'gamma': 'γ',
            'delta': 'δ',
            'epsilon': 'ε',
            'theta': 'θ',
            'lambda': 'λ',
            'mu': 'μ',
            'pi': 'π',
            'sigma': 'σ',
            'tau': 'τ',
            'phi': 'φ',
            'chi': 'χ',
            'psi': 'ψ',
            'omega': 'ω'
        }
        return latex_to_unicode.get(latex_cmd, latex_cmd)

    def _rebuild_json_from_text(self, content: str) -> Dict[str, Any]:
        fields_found = {}
        confidence = 0.0
        reasoning = "Rebuilt from malformed JSON response"
        source_sections = []
        
        for field_name in self.schemas.keys():
            patterns = [
                rf'"{field_name}":\s*"([^"]*)"',
                rf'"{field_name}":\s*([^,}}\]]*)',
                rf'{field_name}:\s*"([^"]*)"',
                rf'{field_name}:\s*([^,}}\]]*)'
            ]
            
            for pattern in patterns:
                match = re.search(pattern, content, re.IGNORECASE)
                if match:
                    value = match.group(1).strip()
                    if value and value.lower() not in ['null', 'none', '']:
                        fields_found[field_name] = value
                        confidence = max(confidence, 0.3)
                    break
        
        conf_match = re.search(r'"confidence":\s*([\d.]+)', content)
        if conf_match:
            try:
                confidence = max(confidence, float(conf_match.group(1)))
            except ValueError:
                pass
        
        reasoning_patterns = [
            r'"reasoning":\s*"([^"]*)"',
            r'"reasoning":\s*([^,}}\]]*)',
            r'reasoning":\s*"([^"]*)"'
        ]
        
        for pattern in reasoning_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                reasoning = match.group(1).strip()
                break
        
        source_match = re.search(r'"source_sections":\s*\[([^\]]*)\]', content)
        if source_match:
            sources = source_match.group(1)
            source_sections = [s.strip().strip('"') for s in sources.split(',') if s.strip()]
        
        if fields_found or confidence > 0:
            return {
                "fields": {field: fields_found.get(field) for field in self.schemas.keys()},
                "confidence": confidence,
                "reasoning": reasoning,
                "source_sections": source_sections or ["rebuilt_from_malformed"]
            }
        
        return None

    def _create_extraction_prompt(self, context: str) -> str:
        """Create extraction prompt for the category."""
        
        prompt = f"""Extract {self.category.value.replace('_', ' ').title()} information from this clinical protocol context.

Fields to extract:
{json.dumps(self.schemas, indent=2)}

Context from relevant document sections:
{context[:1500]}

CRITICAL INSTRUCTIONS:
1. Extract each field if clearly present in the context
2. Return null for fields not found
3. Provide confidence (0.0-1.0) based on clarity
4. Keep reasoning under 200 characters
5. RESPOND WITH ONLY VALID JSON - NO MARKDOWN, NO EXPLANATIONS, NO EXTRA TEXT

Required JSON format (copy exactly):
{{"fields": {{{", ".join([f'"{field}": null' for field in self.schemas.keys()])}}}, "confidence": 0.0, "reasoning": "Brief explanation", "source_sections": []}}

Replace null values with actual extracted data where found."""
        
        return prompt


class VectorAgenticCoordinator:
    """Coordinator that manages vector-based agentic extraction."""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_db = VectorDatabase()
        self.specialist_agents = {}
        self.ae_qna_agent = AdverseEventsAgent()
        self.conmed_qna_agent = ConcomitantMedicationsAgent()
        
        # Initialize specialist agents
        for category in ExtractionCategory:
            if category in (ExtractionCategory.ADVERSE_EVENTS, ExtractionCategory.CONCOMITANT_MEDICATIONS):
                # Use generic AE/ConMed Q&A agents instead of hardcoded schema
                continue
            self.specialist_agents[category] = VectorSpecialistAgent(category)
    
    def process_document(self, document_content: str, selected_categories: List[str] = None) -> Dict[str, Any]:
        chunks = self.document_processor.process_document(document_content)
        self.vector_db.clear()
        self.vector_db.add_chunks(chunks)
        vector_stats = self.vector_db.get_stats()
        
        if selected_categories:
            categories_to_extract = []
            for cat_name in selected_categories:
                try:
                    category = ExtractionCategory(cat_name.lower())
                    categories_to_extract.append(category)
                except ValueError:
                    pass
        else:
            categories_to_extract = self._auto_detect_categories()
        
        extraction_results = {}
        
        if len(categories_to_extract) > 1:
            extraction_results = self._parallel_extraction(categories_to_extract)
        else:
            for category in categories_to_extract:
                if category == ExtractionCategory.ADVERSE_EVENTS:
                    result = self.ae_qna_agent.extract_from_vector_db(self.vector_db)
                elif category == ExtractionCategory.CONCOMITANT_MEDICATIONS:
                    result = self.conmed_qna_agent.extract_from_vector_db(self.vector_db)
                else:
                    agent = self.specialist_agents[category]
                    result = agent.extract_from_vector_db(self.vector_db)
                extraction_results[category.value] = {
                    "fields": result.fields,
                    "confidence": result.confidence,
                    "source_sections": result.source_sections,
                    "agent_reasoning": result.agent_reasoning
                }
                
        final_results = {
            "extraction_metadata": {
                "system_type": "vector_agentic",
                "document_chunks": len(chunks),
                "vector_db_stats": vector_stats,
                "categories_processed": [cat.value for cat in categories_to_extract],
                "extraction_approach": "parallel" if len(categories_to_extract) > 1 else "sequential",
                "overall_confidence": sum(r["confidence"] for r in extraction_results.values()) / len(extraction_results) if extraction_results else 0.0
            },
            "category_extractions": extraction_results
        }
        
        return final_results
    
    def _auto_detect_categories(self) -> List[ExtractionCategory]:
        category_scores = {}
        test_queries = {
            ExtractionCategory.DEMOGRAPHICS: ["age participants subjects"],
            ExtractionCategory.ADVERSE_EVENTS: ["safety adverse events toxicity"],
            ExtractionCategory.EFFICACY_ENDPOINTS: ["efficacy endpoint outcome"],
            ExtractionCategory.INCLUSION_CRITERIA: ["inclusion criteria eligible"],
            ExtractionCategory.EXCLUSION_CRITERIA: ["exclusion criteria exclude"],
            ExtractionCategory.STUDY_DESIGN: ["study design randomized"],
            ExtractionCategory.DOSING_REGIMEN: ["dose dosing administration"],
            ExtractionCategory.STATISTICAL_ANALYSIS: ["statistical analysis sample"],
            ExtractionCategory.VITAL_SIGNS: ["vital signs blood pressure pulse temperature"],
            ExtractionCategory.CONCOMITANT_MEDICATIONS: ["concomitant medications prohibited drugs"],
            ExtractionCategory.MEDICAL_HISTORY: ["medical history prior conditions"],
            ExtractionCategory.LABORATORY_TESTS: ["laboratory tests CBC hematology chemistry"],
            ExtractionCategory.PHARMACOKINETICS: ["pharmacokinetic PK sampling"],
            ExtractionCategory.ECG: ["ECG electrocardiogram QT QTc"]
        }
        
        for category, queries in test_queries.items():
            results = self.vector_db.search(queries[0], top_k=3)
            if results:
                avg_score = sum(score for _, score in results) / len(results)
                category_scores[category] = avg_score
        
        relevant_categories = [
            cat for cat, score in category_scores.items() 
            if score > 0.10
        ]
        
        if not relevant_categories:
            relevant_categories = [
                ExtractionCategory.DEMOGRAPHICS,
                ExtractionCategory.ADVERSE_EVENTS,
                ExtractionCategory.EFFICACY_ENDPOINTS,
                ExtractionCategory.STUDY_DESIGN
            ]
        
        return relevant_categories
    
    def _parallel_extraction(self, categories: List[ExtractionCategory]) -> Dict[str, Any]:
        results = {}
        
        with ThreadPoolExecutor(max_workers=min(len(categories), 8)) as executor:
            future_to_category = {}
            for category in categories:
                if category == ExtractionCategory.ADVERSE_EVENTS:
                    future = executor.submit(self.ae_qna_agent.extract_from_vector_db, self.vector_db)
                elif category == ExtractionCategory.CONCOMITANT_MEDICATIONS:
                    future = executor.submit(self.conmed_qna_agent.extract_from_vector_db, self.vector_db)
                else:
                    future = executor.submit(self.specialist_agents[category].extract_from_vector_db, self.vector_db)
                future_to_category[future] = category
            
            for future in as_completed(future_to_category):
                category = future_to_category[future]
                try:
                    result = future.result()
                    results[category.value] = {
                        "fields": result.fields,
                        "confidence": result.confidence,
                        "source_sections": result.source_sections,
                        "agent_reasoning": result.agent_reasoning
                    }
                    
                except Exception as e:
                    results[category.value] = {
                        "fields": {},
                        "confidence": 0.0,
                        "source_sections": ["parallel_extraction_error"],
                        "agent_reasoning": f"Parallel extraction failed: {str(e)}"
                    }
        
        return results
    
    def process_file(self, file_path: str, categories: List[str] = None) -> Dict[str, Any]:
        """Process a file using vector-based agentic extraction."""
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return self.process_document(content, categories)
            
        except Exception as e:
            return {"error": f"Error processing file {file_path}: {str(e)}"}


def main():
    """Demo the vector-based agentic extraction system."""
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        return
    
    # Find protocol documents
    from pathlib import Path
    
    protocol_dir = Path("../protocol documents")
    if not protocol_dir.exists():
        print("❌ Protocol documents directory not found!")
        return
    
    protocol_files = list(protocol_dir.glob("*.md"))
    if not protocol_files:
        print("❌ No protocol documents found!")
        return
    
    # Test with first protocol
    test_file = protocol_files[0]
    print(f"🧪 Testing vector-based agentic extraction on: {test_file.name}")
    
    # Create coordinator and run extraction
    coordinator = VectorAgenticCoordinator()
    
    # Test with specific categories
    test_categories = ["demographics", "adverse_events", "efficacy_endpoints"]
    
    results = coordinator.process_file(str(test_file), test_categories)
    
    # Save results
    output_file = f"vector_agentic_extraction_{test_file.stem}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"📁 Results saved to: {output_file}")
    
    # Show summary
    if "category_extractions" in results:
        print(f"\n📊 Extraction Summary:")
        for category, data in results["category_extractions"].items():
            if "fields" in data:
                found_fields = sum(1 for v in data["fields"].values() if v is not None and v != "")
                total_fields = len(data["fields"])
                confidence = data.get("confidence", 0.0)
                print(f"   {category.replace('_', ' ').title()}: {found_fields}/{total_fields} fields (confidence: {confidence:.2f})")


if __name__ == "__main__":
    main()
