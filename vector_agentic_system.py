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
from langchain_core.messages import SystemMessage, HumanMessage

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
    BIOMARKERS = "biomarkers"
    CRF_HEADER_INFORMATION = "crf_header_information"
    CRF_SAFETY_MODULES = "crf_safety_modules"
    CRF_EFFICACY_MODULES = "crf_efficacy_modules"
    CRF_DESIGN_PROCESS = "crf_design_process"
    CRF_TEMPLATE_LIBRARY = "crf_template_library"
    CRF_REVIEW_APPROVAL = "crf_review_approval"
    CRF_DEMOGRAPHIC_MODULE = "crf_demographic_module"
    CRF_ADVERSE_EVENTS_MODULE = "crf_adverse_events_module"
    CRF_MEDICAL_HISTORY_MODULE = "crf_medical_history_module"
    CRF_PHYSICAL_EXAMINATION_MODULE = "crf_physical_examination_module"
    CRF_VITAL_SIGNS_MODULE = "crf_vital_signs_module"
    CRF_CONCOMITANT_MEDICATIONS_MODULE = "crf_concomitant_medications_module"
    CRF_DEATH_MODULE = "crf_death_module"
    CRF_INCLUSION_EXCLUSION_MODULE = "crf_inclusion_exclusion_module"
    CRF_LABORATORY_TESTS_MODULE = "crf_laboratory_tests_module"
    CRF_ECG_MODULE = "crf_ecg_module"
    CRF_IMAGING_STUDIES_MODULE = "crf_imaging_studies_module"
    CRF_BIOMARKER_COLLECTION_MODULE = "crf_biomarker_collection_module"
    CRF_PHARMACOKINETICS_MODULE = "crf_pharmacokinetics_module"
    CRF_EFFICACY_ASSESSMENTS_MODULE = "crf_efficacy_assessments_module"
    CRF_RESPONSE_EVALUATION_MODULE = "crf_response_evaluation_module"
    CRF_FOLLOW_UP_SURVIVAL_MODULE = "crf_follow_up_survival_module"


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
            max_tokens=1000  # Increased to reduce truncation issues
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
                "population_type": "Target population description",
                "sample_size": "Planned enrollment or sample size",
                "health_status": "Required health status or condition"
            },
            ExtractionCategory.ADVERSE_EVENTS: {
                "primary_safety_endpoint": "Primary safety outcome measure",
                "dose_limiting_toxicity": "Definition of dose-limiting toxicity (DLT)",
                "adr_reporting": "Adverse drug reaction reporting timeline",
                "safety_monitoring_frequency": "Frequency of safety assessments",
                "stopping_rules": "Safety stopping rules or criteria"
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
            ExtractionCategory.BIOMARKERS: {
                "biomarker_types": "Types of biomarkers assessed",
                "collection_timing": "When biomarker samples are collected",
                "analytical_methods": "Biomarker analytical methods",
                "biomarker_endpoints": "Biomarker-related endpoints",
                "correlative_studies": "Correlative biomarker studies"
            },
            
            # CRF Development Process Schemas (based on details.txt requirements)
            ExtractionCategory.CRF_HEADER_INFORMATION: {
                "study_number": "Study identification number on CRF",
                "site_centre_number": "Site or centre number identification",
                "subject_identification": "Subject identification number format and requirements",
                "page_numbering": "CRF page numbering system",
                "case_book_structure": "How CRF pages are organized into case books",
                "visit_identification": "Visit identification and tracking on CRFs"
            },
            
            ExtractionCategory.CRF_SAFETY_MODULES: {
                "demographic_module": "Demographic data collection requirements",
                "adverse_events_module": "Adverse events reporting and tracking",
                "medical_history_module": "Medical history data collection",
                "physical_examination_module": "Physical examination findings documentation",
                "vital_signs_module": "Vital signs measurement and recording",
                "concomitant_medications_module": "Concomitant medications tracking",
                "death_module": "Death reporting and documentation",
                "inclusion_exclusion_module": "Inclusion/exclusion criteria verification",
                "standard_modules": "Standard CRF modules that can be customized per protocol"
            },
            
            ExtractionCategory.CRF_EFFICACY_MODULES: {
                "primary_endpoints": "Primary efficacy endpoints data collection",
                "secondary_endpoints": "Secondary efficacy endpoints data collection",
                "quality_of_life": "Quality of life (QOL) questionnaires and assessments",
                "diagnostic_tests": "Required diagnostic tests (labs, ECG, etc.)",
                "baseline_measurements": "Baseline measurements for efficacy assessment",
                "efficacy_assessments": "Key efficacy assessment procedures and timing",
                "biomarker_collection": "Biomarker sample collection for efficacy analysis"
            },
            
            ExtractionCategory.CRF_DESIGN_PROCESS: {
                "design_team_structure": "CRF design team composition and roles",
                "design_workflow": "Step-by-step CRF design process",
                "stakeholder_involvement": "Involvement of data managers, statisticians, monitors, etc.",
                "protocol_analysis": "Analysis of protocol objectives and endpoints",
                "schedule_assessment": "Review of schedule of assessments",
                "key_data_points": "Identification of all key safety and efficacy data points"
            },
            
            ExtractionCategory.CRF_TEMPLATE_LIBRARY: {
                "internal_templates": "Internal CRF forms and template library",
                "edc_templates": "EDC CRF forms and template library",
                "sponsor_requirements": "Sponsor-specific CRF template requirements",
                "therapeutic_area_templates": "Templates for specific therapeutic areas",
                "standard_modules_library": "Library of standard CRF modules",
                "template_customization": "How templates are customized per protocol"
            },
            
            ExtractionCategory.CRF_REVIEW_APPROVAL: {
                "review_team_composition": "Review and approval team structure",
                "stakeholder_review_process": "Review process involving all stakeholders",
                "comment_incorporation": "Process for incorporating stakeholder comments",
                "draft_version_iterations": "Iterative review and update process",
                "sponsor_review_process": "Sponsor review and approval process",
                "final_approval_workflow": "Final CRF approval workflow and sign-off"
            },
            
            # Individual CRF Module Schemas
            ExtractionCategory.CRF_DEMOGRAPHIC_MODULE: {
                "demographic_fields": "Specific demographic fields collected (age, gender, race, etc.)",
                "address_information": "Address and contact information requirements",
                "identification_fields": "Patient identification fields (initials, DOB, etc.)",
                "eligibility_demographics": "Demographic criteria for study eligibility",
                "stratification_factors": "Demographic factors used for stratification"
            },
            
            ExtractionCategory.CRF_ADVERSE_EVENTS_MODULE: {
                "ae_reporting_fields": "Fields for adverse event reporting",
                "severity_grading": "Adverse event severity grading system",
                "causality_assessment": "Relationship to study treatment assessment",
                "reporting_timelines": "Timelines for adverse event reporting",
                "serious_ae_criteria": "Criteria for serious adverse events"
            },
            
            ExtractionCategory.CRF_MEDICAL_HISTORY_MODULE: {
                "medical_history_fields": "Medical history data collection fields",
                "prior_therapy_tracking": "Previous therapy and treatment history",
                "surgical_history": "Surgical history documentation",
                "concurrent_conditions": "Concurrent medical conditions tracking",
                "family_history": "Family medical history requirements"
            },
            
            ExtractionCategory.CRF_PHYSICAL_EXAMINATION_MODULE: {
                "examination_components": "Components of physical examination",
                "abnormal_findings": "Documentation of abnormal findings",
                "examination_frequency": "Frequency of physical examinations",
                "targeted_assessments": "Disease-specific physical assessments",
                "examination_standards": "Standardized examination procedures"
            },
            
            ExtractionCategory.CRF_VITAL_SIGNS_MODULE: {
                "vital_signs_parameters": "Vital signs parameters measured",
                "measurement_procedures": "Procedures for vital signs measurement",
                "normal_ranges": "Normal ranges and reference values",
                "measurement_frequency": "Frequency of vital signs assessment",
                "equipment_requirements": "Equipment requirements for measurements"
            },
            
            ExtractionCategory.CRF_CONCOMITANT_MEDICATIONS_MODULE: {
                "medication_tracking": "Concomitant medication tracking requirements",
                "prohibited_medications": "Prohibited medications and restrictions",
                "dosing_information": "Dosing and administration details",
                "medication_timing": "Timing relative to study treatment",
                "drug_interactions": "Potential drug interaction monitoring"
            },
            
            ExtractionCategory.CRF_DEATH_MODULE: {
                "death_reporting": "Death reporting requirements and procedures",
                "cause_of_death": "Cause of death determination",
                "autopsy_requirements": "Autopsy requirements if applicable",
                "death_timeline": "Timeline for death reporting",
                "related_assessments": "Assessments related to patient death"
            },
            
            ExtractionCategory.CRF_INCLUSION_EXCLUSION_MODULE: {
                "inclusion_checklist": "Inclusion criteria checklist and verification",
                "exclusion_checklist": "Exclusion criteria checklist and verification",
                "eligibility_documentation": "Documentation requirements for eligibility",
                "screening_procedures": "Screening procedures and assessments",
                "eligibility_timeline": "Timeline for eligibility assessment"
            },
            
            # Additional Assessment and Procedure CRF Module Schemas
            ExtractionCategory.CRF_LABORATORY_TESTS_MODULE: {
                "laboratory_parameters": "Laboratory parameters and tests required",
                "sample_collection": "Sample collection procedures and timing",
                "reference_ranges": "Normal reference ranges and values",
                "lab_frequency": "Frequency of laboratory assessments",
                "special_tests": "Special or disease-specific laboratory tests"
            },
            
            ExtractionCategory.CRF_ECG_MODULE: {
                "ecg_procedures": "ECG recording procedures and standards",
                "ecg_parameters": "ECG parameters measured (QT, QRS, etc.)",
                "ecg_timing": "Timing and frequency of ECG recordings",
                "ecg_interpretation": "ECG interpretation and review requirements",
                "ecg_abnormalities": "Documentation of ECG abnormalities"
            },
            
            ExtractionCategory.CRF_IMAGING_STUDIES_MODULE: {
                "imaging_modalities": "Types of imaging studies required",
                "imaging_frequency": "Frequency and timing of imaging",
                "image_assessment": "Image assessment and measurement procedures",
                "imaging_standards": "Imaging standards and protocols",
                "image_review": "Image review and interpretation procedures"
            },
            
            ExtractionCategory.CRF_BIOMARKER_COLLECTION_MODULE: {
                "biomarker_types": "Types of biomarkers collected",
                "collection_procedures": "Biomarker sample collection procedures",
                "storage_requirements": "Sample storage and handling requirements",
                "analysis_methods": "Biomarker analysis and assay methods",
                "collection_timing": "Timing of biomarker sample collection"
            },
            
            ExtractionCategory.CRF_PHARMACOKINETICS_MODULE: {
                "pk_sampling": "Pharmacokinetic sampling schedule and procedures",
                "pk_parameters": "PK parameters measured and calculated",
                "sample_handling": "PK sample handling and processing",
                "pk_analysis": "Pharmacokinetic analysis methods",
                "pk_timing": "Timing of PK sample collection"
            },
            
            ExtractionCategory.CRF_EFFICACY_ASSESSMENTS_MODULE: {
                "assessment_methods": "Efficacy assessment methods and criteria",
                "response_criteria": "Response evaluation criteria (RECIST, etc.)",
                "assessment_timing": "Timing and frequency of efficacy assessments",
                "measurement_procedures": "Tumor measurement and evaluation procedures",
                "assessment_standards": "Standardized efficacy assessment protocols"
            },
            
            ExtractionCategory.CRF_RESPONSE_EVALUATION_MODULE: {
                "response_categories": "Response categories and definitions",
                "progression_criteria": "Disease progression criteria",
                "response_confirmation": "Response confirmation requirements",
                "evaluation_schedule": "Response evaluation schedule and timing",
                "assessment_documentation": "Response assessment documentation requirements"
            },
            
            ExtractionCategory.CRF_FOLLOW_UP_SURVIVAL_MODULE: {
                "follow_up_schedule": "Follow-up visit schedule and procedures",
                "survival_endpoints": "Survival endpoints and definitions",
                "follow_up_assessments": "Assessments performed during follow-up",
                "contact_procedures": "Patient contact and tracking procedures",
                "data_collection": "Follow-up data collection requirements"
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
            ExtractionCategory.ADVERSE_EVENTS: [
                "adverse events safety toxicity",
                "dose limiting toxicity DLT",
                "adverse drug reaction reporting",
                "safety monitoring assessments",
                "stopping rules safety criteria"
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
            ExtractionCategory.BIOMARKERS: [
                "biomarker biomarkers correlative",
                "molecular markers assays",
                "biomarker collection timing",
                "correlative studies samples",
                "biomarker endpoints analysis"
            ],
            ExtractionCategory.CRF_HEADER_INFORMATION: [
                "study number site centre subject identification",
                "CRF header patient identification",
                "case book CRF pages visit",
                "study ID site number subject number",
                "header information key identifying",
                "patient case book identification"
            ],
            
            ExtractionCategory.CRF_SAFETY_MODULES: [
                "safety modules demographic adverse events",
                "medical history physical examination vital signs",
                "concomitant medications death inclusion exclusion",
                "standard CRF modules safety analysis",
                "demographic adverse events medical history",
                "safety related modules standard templates"
            ],
            
            ExtractionCategory.CRF_EFFICACY_MODULES: [
                "efficacy modules primary secondary endpoints",
                "quality of life QOL questionnaires",
                "diagnostic tests labs ECG baseline",
                "efficacy endpoints measurements",
                "primary secondary efficacy data",
                "baseline measurements efficacy assessment"
            ],
            
            ExtractionCategory.CRF_DESIGN_PROCESS: [
                "CRF design team data manager",
                "protocol objectives endpoints design",
                "schedule assessments key data points",
                "CRF preparation designer workflow",
                "stakeholders statisticians monitors",
                "design process protocol analysis"
            ],
            
            ExtractionCategory.CRF_TEMPLATE_LIBRARY: [
                "template library CRF forms EDC",
                "standard templates therapeutic area",
                "sponsor requirements CRF templates",
                "internal template library customization",
                "CRF templates standardized modules",
                "template library uniformity design"
            ],
            
            ExtractionCategory.CRF_REVIEW_APPROVAL: [
                "review approval team data manager",
                "stakeholder review comments incorporation",
                "draft version CRF review process",
                "sponsor review approval final",
                "statisticians database designer monitors",
                "final approved CRF workflow"
            ],
            
            # Individual CRF Module Search Queries
            ExtractionCategory.CRF_DEMOGRAPHIC_MODULE: [
                "demographic data address zip sex race",
                "participant demographics eligibility checklist",
                "age gender ethnicity initials DOB",
                "demographic fields stratification parameters",
                "patient identification demographics"
            ],
            
            ExtractionCategory.CRF_ADVERSE_EVENTS_MODULE: [
                "adverse events grading toxicity scale",
                "AE reporting serious adverse events",
                "safety monitoring adverse event forms",
                "toxicity grading CTCAE adverse",
                "serious adverse events SAE reporting"
            ],
            
            ExtractionCategory.CRF_MEDICAL_HISTORY_MODULE: [
                "medical history prior therapy past",
                "surgical history medical conditions",
                "on-study form prior therapy",
                "past medical surgical history",
                "medical history documentation"
            ],
            
            ExtractionCategory.CRF_PHYSICAL_EXAMINATION_MODULE: [
                "physical examination findings documentation",
                "physical exam assessment abnormal",
                "examination components procedures",
                "clinical examination physical findings",
                "physical assessment examination"
            ],
            
            ExtractionCategory.CRF_VITAL_SIGNS_MODULE: [
                "vital signs measurement recording",
                "blood pressure pulse temperature",
                "height weight vital signs",
                "vital sign assessments procedures",
                "physiologic measurements vital"
            ],
            
            ExtractionCategory.CRF_CONCOMITANT_MEDICATIONS_MODULE: [
                "concomitant medications prohibited drugs",
                "concurrent therapy medications",
                "drug administration concomitant",
                "medication tracking concurrent",
                "prohibited medications restrictions"
            ],
            
            ExtractionCategory.CRF_DEATH_MODULE: [
                "death reporting procedures cause",
                "patient death documentation",
                "mortality death assessment",
                "death related assessments",
                "off study death form"
            ],
            
            ExtractionCategory.CRF_INCLUSION_EXCLUSION_MODULE: [
                "inclusion exclusion criteria checklist",
                "eligibility screening requirements",
                "eligibility checklist parameters",
                "screening procedures eligibility",
                "inclusion exclusion verification"
            ],
            
            # Additional Assessment and Procedure CRF Module Search Queries
            ExtractionCategory.CRF_LABORATORY_TESTS_MODULE: [
                "laboratory tests lab assessments",
                "blood chemistry hematology CBC",
                "lab values reference ranges",
                "laboratory parameters testing",
                "clinical laboratory assessments"
            ],
            
            ExtractionCategory.CRF_ECG_MODULE: [
                "ECG electrocardiogram recording",
                "QT QRS interval cardiac",
                "12-lead ECG assessment",
                "electrocardiographic monitoring",
                "cardiac rhythm assessment"
            ],
            
            ExtractionCategory.CRF_IMAGING_STUDIES_MODULE: [
                "imaging studies CT MRI",
                "radiological assessment scans",
                "tumor imaging assessment",
                "imaging evaluation procedures",
                "radiologic studies imaging"
            ],
            
            ExtractionCategory.CRF_BIOMARKER_COLLECTION_MODULE: [
                "biomarker collection sampling",
                "biomarker analysis specimens",
                "correlative studies biomarkers",
                "biomarker sample collection",
                "molecular marker assessment"
            ],
            
            ExtractionCategory.CRF_PHARMACOKINETICS_MODULE: [
                "pharmacokinetic PK sampling",
                "PK analysis blood samples",
                "drug concentration levels",
                "pharmacokinetic assessment",
                "PK parameters analysis"
            ],
            
            ExtractionCategory.CRF_EFFICACY_ASSESSMENTS_MODULE: [
                "efficacy assessment evaluation",
                "tumor response assessment",
                "efficacy endpoints evaluation",
                "response evaluation criteria",
                "tumor measurement assessment"
            ],
            
            ExtractionCategory.CRF_RESPONSE_EVALUATION_MODULE: [
                "response evaluation RECIST",
                "tumor response criteria",
                "disease progression assessment",
                "response confirmation evaluation",
                "response assessment documentation"
            ],
            
            ExtractionCategory.CRF_FOLLOW_UP_SURVIVAL_MODULE: [
                "follow-up survival assessment",
                "survival data collection",
                "follow-up visit procedures",
                "survival endpoints tracking",
                "long-term follow-up"
            ]
        }
        
        return query_map.get(self.category, [self.category.value.replace('_', ' ')])
    
    def extract_from_vector_db(self, vector_db: VectorDatabase) -> ExtractionResult:
        """Extract information using vector search for relevant context."""
        
        # Get relevant context using vector search
        search_queries = self.search_queries
        relevant_context = vector_db.get_relevant_context(
            search_queries, 
            max_chunks_per_query=3,  # Fewer chunks to stay within context limits
            similarity_threshold=0.2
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
{context[:3000]}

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
        
        # Initialize specialist agents
        for category in ExtractionCategory:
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
            ExtractionCategory.BIOMARKERS: ["biomarker correlative"],
            ExtractionCategory.CRF_HEADER_INFORMATION: ["study number site subject identification"],
            ExtractionCategory.CRF_SAFETY_MODULES: ["case report form CRF adverse events"],
            ExtractionCategory.CRF_EFFICACY_MODULES: ["CRF efficacy assessment baseline"],
            ExtractionCategory.CRF_DESIGN_PROCESS: ["CRF design data manager"],
            ExtractionCategory.CRF_TEMPLATE_LIBRARY: ["CRF template standard forms"],
            ExtractionCategory.CRF_REVIEW_APPROVAL: ["CRF review approval process"],
            
            # Individual CRF Module Auto-Detection
            ExtractionCategory.CRF_DEMOGRAPHIC_MODULE: ["demographic data eligibility"],
            ExtractionCategory.CRF_ADVERSE_EVENTS_MODULE: ["adverse events AE reporting"],
            ExtractionCategory.CRF_MEDICAL_HISTORY_MODULE: ["medical history prior therapy"],
            ExtractionCategory.CRF_PHYSICAL_EXAMINATION_MODULE: ["physical examination findings"],
            ExtractionCategory.CRF_VITAL_SIGNS_MODULE: ["vital signs measurement"],
            ExtractionCategory.CRF_CONCOMITANT_MEDICATIONS_MODULE: ["concomitant medications"],
            ExtractionCategory.CRF_DEATH_MODULE: ["death reporting"],
            ExtractionCategory.CRF_INCLUSION_EXCLUSION_MODULE: ["inclusion exclusion criteria"],
            
            # Additional Assessment and Procedure CRF Module Auto-Detection
            ExtractionCategory.CRF_LABORATORY_TESTS_MODULE: ["laboratory tests lab assessments"],
            ExtractionCategory.CRF_ECG_MODULE: ["ECG electrocardiogram"],
            ExtractionCategory.CRF_IMAGING_STUDIES_MODULE: ["imaging studies CT"],
            ExtractionCategory.CRF_BIOMARKER_COLLECTION_MODULE: ["biomarker collection"],
            ExtractionCategory.CRF_PHARMACOKINETICS_MODULE: ["pharmacokinetic PK"],
            ExtractionCategory.CRF_EFFICACY_ASSESSMENTS_MODULE: ["efficacy assessment"],
            ExtractionCategory.CRF_RESPONSE_EVALUATION_MODULE: ["response evaluation RECIST"],
            ExtractionCategory.CRF_FOLLOW_UP_SURVIVAL_MODULE: ["follow-up survival"]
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
                ExtractionCategory.EFFICACY_ENDPOINTS,
                ExtractionCategory.STUDY_DESIGN,
                ExtractionCategory.CRF_SAFETY_MODULES,
                ExtractionCategory.CRF_HEADER_INFORMATION
            ]
        
        crf_categories = [
            ExtractionCategory.CRF_SAFETY_MODULES,
            ExtractionCategory.CRF_HEADER_INFORMATION,
            ExtractionCategory.CRF_EFFICACY_MODULES
        ]
        
        crf_found = any(cat in relevant_categories for cat in crf_categories)
        if not crf_found:
            crf_results = self.vector_db.search("case report form CRF data submission", top_k=2)
            if crf_results and any(score > 0.08 for _, score in crf_results):
                new_crf_categories = [cat for cat in crf_categories if cat not in relevant_categories]
                relevant_categories.extend(new_crf_categories)
        
        return relevant_categories
    
    def _parallel_extraction(self, categories: List[ExtractionCategory]) -> Dict[str, Any]:
        results = {}
        
        with ThreadPoolExecutor(max_workers=min(len(categories), 8)) as executor:
            future_to_category = {
                executor.submit(
                    self.specialist_agents[category].extract_from_vector_db,
                    self.vector_db
                ): category
                for category in categories
            }
            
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
