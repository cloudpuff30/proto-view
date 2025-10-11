#!/usr/bin/env python3
"""
CDASH Mapping Configuration
Maps extracted protocol categories and fields to CDASH (Clinical Data Acquisition Standards Harmonization) domains and variables.
"""

# Category to CDASH Domain Mapping
CATEGORY_TO_CDASH_DOMAIN = {
    "demographics": "DM",  # Demographics
    "vital_signs": "VS",  # Vital Signs
    "medical_history": "MH",  # Medical History
    "concomitant_medications": "CM",  # Concomitant Medications
    "laboratory_tests": "LB",  # Laboratory Test Results
    "ecg": "EG",  # ECG Test Results
    "adverse_events": "AE",  # Adverse Events
    "pharmacokinetics": "PC",  # Pharmacokinetics Concentrations
    "inclusion_criteria": "IE",  # Inclusion/Exclusion Criteria
    "exclusion_criteria": "IE",  # Inclusion/Exclusion Criteria
    "dosing_regimen": "EX",  # Exposure (Drug Administration)
    "efficacy_endpoints": ["TU", "RS", "QS"],  # Multiple: Tumor, Response, Questionnaires
    "study_design": None,  # No direct CDASH domain - protocol metadata
    "safety_monitoring": None,  # Maps to multiple domains (AE, VS, LB, EG)
    "statistical_analysis": None  # No direct CDASH domain - analysis metadata
}

# Field-level mapping to CDASH variables
FIELD_TO_CDASH_VARIABLE = {
    # Demographics (DM Domain)
    "demographics": {
        "age_range": "AGE",
        "gender": "SEX",
        "race": "RACE",
        "ethnicity": "ETHNIC",
        "population_type": "ARMCD",  # Planned Arm Code
        "sample_size": None,  # Protocol-level, not a CDASH variable
        "health_status": None  # May map to MHTERM in Medical History
    },
    
    # Vital Signs (VS Domain)
    "vital_signs": {
        "blood_pressure": ["SYSBP", "DIABP"],  # Systolic and Diastolic BP
        "pulse": "PULSE",  # or HR (Heart Rate)
        "temperature": "TEMP",
        "respiratory_rate": "RESP",
        "oxygen_saturation": "SATO2",  # Oxygen Saturation
        "weight": "WEIGHT",
        "height": "HEIGHT",
        "bmi": "BMI"
    },
    
    # Medical History (MH Domain)
    "medical_history": {
        "prior_medical_conditions": "MHTERM",  # Medical History Term
        "surgical_history": "MHTERM",  # Also MHTERM with MHCAT = "SURGICAL HISTORY"
        "prior_therapy": "MHTERM",  # Or could map to CM for prior medications
        "disease_history": "MHTERM",
        "family_history": "MHTERM",  # MHCAT = "FAMILY HISTORY"
        "cancer_history": "MHTERM",
        "cardiovascular_history": "MHTERM",
        "psychiatric_history": "MHTERM",
        "substance_use": "SUSTOX"  # Substance Use/Toxicity (SU domain) or MHTERM
    },
    
    # Concomitant Medications (CM Domain)
    "concomitant_medications": {
        "prohibited_medications": "CMTRT",  # Reported Name of Med
        "allowed_medications": "CMTRT",
        "medication_restrictions": "CMINDC",  # Indication
        "washout_period": "CMSTDTC",  # Start Date (calculate from this)
        "drug_interactions": "CMINDC",
        "rescue_medications": "CMTRT",
        "documentation_requirements": None,  # Protocol instruction
        "medication_timing": "CMSTDTC"  # Start Date/Time
    },
    
    # Laboratory Tests (LB Domain)
    "laboratory_tests": {
        "hematology_tests": "LBTESTCD",  # Lab Test Code (e.g., WBC, RBC, HGB)
        "chemistry_tests": "LBTESTCD",  # Lab Test Code (e.g., GLUC, CREAT, ALT)
        "coagulation_tests": "LBTESTCD",  # Lab Test Code (e.g., PT, INR, APTT)
        "urinalysis": "LBTESTCD",  # Lab Test Code (e.g., UPROT, UPH)
        "serology_tests": "LBTESTCD",  # Lab Test Code (e.g., HIV, HBV, HCV)
        "reference_ranges": "LBORNRLO/LBORNRHI",  # Normal Range Low/High
        "test_frequency": "LBDY",  # Study Day
        "fasting_requirements": "LBFAST",  # Fasting Status
        "sample_handling": None  # Operational, not CDASH variable
    },
    
    # ECG (EG Domain)
    "ecg": {
        "ecg_type": "EGTESTCD",  # ECG Test Code (e.g., ECGINT for interpretation)
        "ecg_timing": "EGDY",  # Study Day
        "ecg_parameters": "EGTESTCD",  # Test codes: QT, QTC, QRS, PR, HR
        "qtc_monitoring": "QTC",  # QTc-specific test code
        "ecg_abnormalities": "EGORRES",  # Original Result
        "triplicate_ecgs": "EGREPNUM",  # Repeat Number
        "central_reading": "EGEVAL",  # Evaluator (CENTRAL vs LOCAL)
        "ecg_equipment": None  # Operational, not CDASH variable
    },
    
    # Adverse Events (AE Domain)
    "adverse_events": {
        "primary_safety_endpoint": "AETERM",  # AE Term
        "dose_limiting_toxicity": "AESEV",  # Severity (with AETOXGR for grade)
        "adr_reporting": "AESTDTC",  # Start Date/Time
        "safety_monitoring_frequency": "AEENDY",  # End Study Day
        "stopping_rules": None  # Protocol-level rule, not CDASH variable
    },
    
    # Pharmacokinetics (PC Domain)
    "pharmacokinetics": {
        "pk_sampling_schedule": "PCTPTNUM",  # Time Point Number
        "pk_parameters": "PCTESTCD",  # PK Test Code (CMAX, AUC, TMAX)
        "sample_collection": "PCSPEC",  # Specimen Type (e.g., PLASMA, SERUM)
        "sample_processing": None,  # Operational, not CDASH variable
        "pk_analysis_methods": None,  # Analytical method, not CDASH variable
        "sparse_sampling": "PCTPT",  # Time Point Name
        "pk_objectives": None,  # Protocol objective, not CDASH variable
        "drug_levels": "PCORRES"  # Original Result (concentration)
    },
    
    # Inclusion/Exclusion (IE Domain)
    "inclusion_criteria": {
        "disease_requirements": "IETEST",  # Inclusion/Exclusion Test
        "age_requirements": "IETEST",
        "performance_status": "IETEST",
        "prior_therapy": "IETEST",
        "lab_requirements": "IETEST"
    },
    
    # Inclusion/Exclusion (IE Domain)
    "exclusion_criteria": {
        "medical_exclusions": "IETEST",
        "medication_exclusions": "IETEST",
        "lab_exclusions": "IETEST",
        "pregnancy_exclusions": "IETEST",
        "other_exclusions": "IETEST"
    },
    
    # Exposure/Dosing (EX Domain)
    "dosing_regimen": {
        "starting_dose": "EXDOSE",  # Dose
        "dose_escalation": "EXADJ",  # Dose Adjustment
        "administration_route": "EXROUTE",  # Route of Administration
        "dosing_frequency": "EXDOSFRQ",  # Dosing Frequency
        "dose_modifications": "EXADJ"  # Dose Adjustment
    },
    
    # Efficacy Endpoints (Multiple Domains)
    "efficacy_endpoints": {
        "primary_efficacy_endpoint": ["TUTESTCD", "RSTESTCD"],  # Tumor or Response test
        "secondary_endpoints": ["TUTESTCD", "RSTESTCD", "QSTESTCD"],  # Questionnaires too
        "response_criteria": "RSCAT",  # Response Category (e.g., RECIST)
        "endpoint_timing": "RSDY",  # Response Study Day
        "biomarker_endpoints": "LBTESTCD"  # May be in LB domain
    },
    
    # Study Design (No direct CDASH mapping)
    "study_design": {
        "study_type": None,
        "randomization": "ARMCD",  # Planned Arm Code (in DM)
        "blinding": None,
        "control_group": "ARMCD",
        "study_phases": None
    },
    
    # Safety Monitoring (Maps to multiple domains)
    "safety_monitoring": {
        "monitoring_frequency": None,
        "safety_labs": "LBTESTCD",  # LB domain
        "clinical_assessments": None,
        "imaging_safety": None,
        "monitoring_committee": None
    },
    
    # Statistical Analysis (No direct CDASH mapping)
    "statistical_analysis": {
        "sample_size": None,
        "power_calculation": None,
        "primary_analysis": None,
        "interim_analysis": None,
        "significance_level": None
    }
}

# CDASH Domain Descriptions
CDASH_DOMAIN_DESCRIPTIONS = {
    "DM": "Demographics - Subject characteristics (age, sex, race, ethnicity)",
    "VS": "Vital Signs - Blood pressure, pulse, temperature, weight, height",
    "MH": "Medical History - Prior and current medical conditions",
    "CM": "Concomitant Medications - Non-study medications taken during study",
    "LB": "Laboratory Test Results - Hematology, chemistry, urinalysis",
    "EG": "ECG Test Results - Electrocardiogram findings",
    "AE": "Adverse Events - Safety events and toxicities",
    "PC": "Pharmacokinetics Concentrations - Drug concentration measurements",
    "IE": "Inclusion/Exclusion - Eligibility criteria assessment",
    "EX": "Exposure - Study drug administration and dosing",
    "TU": "Tumor Identification - Tumor lesion identification and location",
    "RS": "Disease Response - Overall response assessment (e.g., RECIST)",
    "QS": "Questionnaires - Quality of life and other questionnaires",
    "SU": "Substance Use - Alcohol, tobacco, drug use history"
}

# Helper functions
def get_cdash_domain(category: str) -> str:
    """Get CDASH domain for a category."""
    return CATEGORY_TO_CDASH_DOMAIN.get(category)

def get_cdash_variable(category: str, field: str) -> str:
    """Get CDASH variable for a specific field."""
    category_mapping = FIELD_TO_CDASH_VARIABLE.get(category, {})
    return category_mapping.get(field)

def get_all_cdash_domains() -> dict:
    """Get all CDASH domains with descriptions."""
    return CDASH_DOMAIN_DESCRIPTIONS

def map_extraction_to_cdash(extraction_results: dict) -> dict:
    """
    Map extraction results to CDASH domains.
    
    Args:
        extraction_results: The output from vector_agentic_system
        
    Returns:
        Dictionary with CDASH domain mappings
    """
    cdash_mapping = {}
    
    if "category_extractions" not in extraction_results:
        return cdash_mapping
    
    for category, data in extraction_results["category_extractions"].items():
        domain = get_cdash_domain(category)
        
        if domain is None:
            continue
            
        # Handle multiple domains
        domains = [domain] if isinstance(domain, str) else domain
        
        for cdash_domain in domains:
            if cdash_domain not in cdash_mapping:
                cdash_mapping[cdash_domain] = {
                    "description": CDASH_DOMAIN_DESCRIPTIONS.get(cdash_domain, ""),
                    "source_categories": [],
                    "fields": {}
                }
            
            cdash_mapping[cdash_domain]["source_categories"].append(category)
            
            # Map fields to CDASH variables
            if "fields" in data:
                for field, value in data["fields"].items():
                    cdash_var = get_cdash_variable(category, field)
                    if cdash_var and value:
                        cdash_mapping[cdash_domain]["fields"][cdash_var] = {
                            "value": value,
                            "source_field": field,
                            "source_category": category
                        }
    
    return cdash_mapping


if __name__ == "__main__":
    # Example usage
    print("CDASH Mapping Configuration")
    print("=" * 60)
    print("\nCategory to CDASH Domain Mappings:")
    for category, domain in CATEGORY_TO_CDASH_DOMAIN.items():
        print(f"  {category:<30} -> {domain}")
    
    print("\n\nCDASH Domains:")
    for domain, desc in CDASH_DOMAIN_DESCRIPTIONS.items():
        print(f"  {domain}: {desc}")
