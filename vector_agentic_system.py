#!/usr/bin/env python3
"""
Vector-based Agentic AI system for extracting different categories from protocol documents.
Combines the power of vector search with specialist agents for efficient extraction.
"""

import json
import os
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
            max_tokens=600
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
            print(f"   ⚠️ No relevant context found for {self.category.value}")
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
            result_data = json.loads(response.content.strip())
            
            return ExtractionResult(
                category=self.category,
                fields=result_data.get("fields", {}),
                confidence=result_data.get("confidence", 0.5),
                source_sections=result_data.get("source_sections", []),
                agent_reasoning=result_data.get("reasoning", "")
            )
            
        except Exception as e:
            print(f"   ❌ Error extracting {self.category.value}: {e}")
            return ExtractionResult(
                category=self.category,
                fields={field: None for field in self.schemas.keys()},
                confidence=0.0,
                source_sections=["extraction_error"],
                agent_reasoning=f"Extraction failed: {str(e)}"
            )
    
    def _create_extraction_prompt(self, context: str) -> str:
        """Create extraction prompt for the category."""
        
        prompt = f"""
        Extract {self.category.value.replace('_', ' ').title()} information from this clinical protocol context.
        
        Fields to extract:
        {json.dumps(self.schemas, indent=2)}
        
        Context from relevant document sections:
        {context}
        
        Instructions:
        1. Extract each field if clearly present in the context
        2. Return null for fields not found
        3. Provide confidence (0.0-1.0) based on clarity
        4. Explain your reasoning briefly
        
        Return JSON:
        {{
            "fields": {{
                "field_name": "extracted_value_or_null"
            }},
            "confidence": 0.8,
            "reasoning": "Brief explanation of findings",
            "source_sections": ["section names where info was found"]
        }}
        """
        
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
        """Process document using vector-based agentic extraction."""
        
        print("🤖 Starting Vector-based Agentic Extraction...")
        
        # Step 1: Process document into chunks
        print("📄 Processing document into chunks...")
        chunks = self.document_processor.process_document(document_content)
        print(f"   Created {len(chunks)} chunks")
        
        # Step 2: Add chunks to vector database
        print("🔍 Adding chunks to vector database...")
        self.vector_db.clear()  # Clear previous data
        self.vector_db.add_chunks(chunks)
        
        vector_stats = self.vector_db.get_stats()
        print(f"   Vector DB: {vector_stats['total_chunks']} chunks indexed")
        
        # Step 3: Determine categories to extract
        if selected_categories:
            # Convert string names to enum values
            categories_to_extract = []
            for cat_name in selected_categories:
                try:
                    category = ExtractionCategory(cat_name.lower())
                    categories_to_extract.append(category)
                except ValueError:
                    print(f"   ⚠️ Unknown category: {cat_name}")
        else:
            # Auto-detect categories based on vector search
            categories_to_extract = self._auto_detect_categories()
        
        print(f"🎯 Extracting {len(categories_to_extract)} categories:")
        for cat in categories_to_extract:
            print(f"   - {cat.value.replace('_', ' ').title()}")
        
        # Step 4: Run specialist agents
        extraction_results = {}
        
        if len(categories_to_extract) > 1:
            # Parallel extraction
            print("⚡ Running parallel vector-based extraction...")
            extraction_results = self._parallel_extraction(categories_to_extract)
        else:
            # Sequential extraction
            print("🔄 Running sequential vector-based extraction...")
            for category in categories_to_extract:
                print(f"   🔍 Extracting {category.value.replace('_', ' ').title()}...")
                agent = self.specialist_agents[category]
                result = agent.extract_from_vector_db(self.vector_db)
                extraction_results[category.value] = {
                    "fields": result.fields,
                    "confidence": result.confidence,
                    "source_sections": result.source_sections,
                    "agent_reasoning": result.agent_reasoning
                }
                
                # Show progress
                found_fields = sum(1 for v in result.fields.values() if v is not None)
                print(f"   ✅ Found {found_fields}/{len(result.fields)} fields (confidence: {result.confidence:.2f})")
        
        # Step 5: Compile results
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
        
        print(f"🎉 Vector-based agentic extraction complete!")
        return final_results
    
    def _auto_detect_categories(self) -> List[ExtractionCategory]:
        """Auto-detect relevant categories using vector search."""
        
        print("🔍 Auto-detecting relevant categories...")
        
        # Test categories with simple searches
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
            ExtractionCategory.BIOMARKERS: ["biomarker correlative"]
        }
        
        for category, queries in test_queries.items():
            results = self.vector_db.search(queries[0], top_k=3)
            if results:
                avg_score = sum(score for _, score in results) / len(results)
                category_scores[category] = avg_score
        
        # Select categories with decent scores
        relevant_categories = [
            cat for cat, score in category_scores.items() 
            if score > 0.15  # Threshold for relevance
        ]
        
        # Ensure at least some common categories
        if not relevant_categories:
            relevant_categories = [
                ExtractionCategory.DEMOGRAPHICS,
                ExtractionCategory.EFFICACY_ENDPOINTS,
                ExtractionCategory.STUDY_DESIGN
            ]
        
        print(f"   Detected {len(relevant_categories)} relevant categories")
        return relevant_categories[:6]  # Limit to 6 categories
    
    def _parallel_extraction(self, categories: List[ExtractionCategory]) -> Dict[str, Any]:
        """Run parallel extraction across categories."""
        
        results = {}
        
        with ThreadPoolExecutor(max_workers=min(len(categories), 4)) as executor:
            # Submit extraction tasks
            future_to_category = {
                executor.submit(
                    self.specialist_agents[category].extract_from_vector_db,
                    self.vector_db
                ): category
                for category in categories
            }
            
            # Collect results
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
                    
                    found_fields = sum(1 for v in result.fields.values() if v is not None)
                    print(f"   ✅ {category.value.replace('_', ' ').title()}: {found_fields}/{len(result.fields)} fields (confidence: {result.confidence:.2f})")
                    
                except Exception as e:
                    print(f"   ❌ Error in {category.value}: {e}")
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
