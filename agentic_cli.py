#!/usr/bin/env python3
"""
Command Line Interface for the Agentic Extraction System.
Provides easy access to different extraction approaches and categories.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from vector_agentic_system import VectorAgenticCoordinator, ExtractionCategory


def list_available_categories():
    """List all available extraction categories."""
    print("\n📋 Available Extraction Categories:")
    print("=" * 50)
    
    category_descriptions = {
        "demographics": "Age, gender, population characteristics",
        "adverse_events": "Safety events, toxicity monitoring",
        "efficacy_endpoints": "Primary/secondary endpoints, outcomes",
        "inclusion_criteria": "Patient inclusion requirements",
        "exclusion_criteria": "Patient exclusion requirements",
        "study_design": "Trial design, randomization, blinding",
        "dosing_regimen": "Drug dosing, administration schedule",
        "safety_monitoring": "Safety assessments, monitoring plans",
        "statistical_analysis": "Statistical methods, sample size",
        "biomarkers": "Biomarker assessments, correlative studies",
        "crf_header_information": "Study/site/subject identification, case book structure",
        "crf_safety_modules": "Demographics, adverse events, medical history, vital signs",
        "crf_efficacy_modules": "Primary/secondary endpoints, QOL, diagnostic tests",
        "crf_design_process": "Design team, workflow, protocol analysis, key data points",
        "crf_template_library": "Internal/EDC templates, standardization, customization",
        "crf_review_approval": "Stakeholder review, comment incorporation, final approval",

        "crf_demographic_module": "Demographic data fields, address, identification",
        "crf_adverse_events_module": "AE reporting fields, severity grading, causality",
        "crf_medical_history_module": "Medical history, prior therapy, surgical history",
        "crf_physical_examination_module": "Physical exam components, abnormal findings",
        "crf_vital_signs_module": "Vital signs parameters, measurement procedures",
        "crf_concomitant_medications_module": "Medication tracking, prohibited drugs",
        "crf_death_module": "Death reporting procedures, cause determination",
        "crf_inclusion_exclusion_module": "Eligibility checklist, screening procedures",

        "crf_laboratory_tests_module": "Lab tests, parameters, reference ranges, frequency",
        "crf_ecg_module": "ECG procedures, parameters, timing, interpretation",
        "crf_imaging_studies_module": "Imaging modalities, frequency, assessment procedures",
        "crf_biomarker_collection_module": "Biomarker types, collection, storage, analysis",
        "crf_pharmacokinetics_module": "PK sampling, parameters, analysis methods",
        "crf_efficacy_assessments_module": "Efficacy methods, criteria, timing, procedures",
        "crf_response_evaluation_module": "Response criteria, progression, confirmation",
        "crf_follow_up_survival_module": "Follow-up schedule, survival endpoints, tracking"
    }
    
    for i, (category, description) in enumerate(category_descriptions.items(), 1):
        print(f"{i:2}. {category.replace('_', ' ').title():<25} - {description}")
    
    print("\nExample usage:")
    print("  python agentic_cli.py protocol.md --categories demographics adverse_events")
    print("  python agentic_cli.py protocol.md --all-categories")
    print("  python agentic_cli.py protocol.md --output results.json")


def run_vector_extraction(file_path: str, categories: list = None):
    """Run vector-based agentic extraction using the same vector DB as metadata extraction."""
    
    print(f"🔍 Running Vector-based Agentic Extraction on: {Path(file_path).name}")
    print("-" * 60)
    
    coordinator = VectorAgenticCoordinator()
    results = coordinator.process_file(file_path, categories)
    
    return results


def display_results_summary(results: dict):
    """Display a summary of extraction results."""
    
    if "error" in results:
        print(f"❌ Error: {results['error']}")
        return
    
    print("\n📊 EXTRACTION RESULTS SUMMARY")
    print("=" * 60)
    
    # Show metadata
    if "extraction_metadata" in results:
        metadata = results["extraction_metadata"]
        print(f"System Type: {metadata.get('system_type', 'basic')}")
        processed_cats = metadata.get('categories_processed', [])
        print(f"Categories Processed: {len(processed_cats)}")
        print(f"Overall Confidence: {metadata.get('overall_confidence', 0.0):.2f}")
        if len(processed_cats) > 8:
            print(f"Categories: {', '.join(processed_cats[:8])}... (+{len(processed_cats)-8} more)")
    
    # Show category results
    if "category_extractions" in results:
        print(f"\n🔍 Category Extraction Results:")
        
        for category, data in results["category_extractions"].items():
            print(f"\n  📂 {category.replace('_', ' ').title()}:")
            
            if "fields" in data:
                fields = data["fields"]
                found_fields = [k for k, v in fields.items() if v is not None and v != ""]
                total_fields = len(fields)
                confidence = data.get("confidence", 0.0)
                
                print(f"     Fields Found: {len(found_fields)}/{total_fields}")
                print(f"     Confidence: {confidence:.2f}")
                
                # Show found fields
                for field_name in found_fields[:3]:  # Show first 3 found fields
                    value = fields[field_name]
                    if isinstance(value, str) and len(value) > 60:
                        value = value[:60] + "..."
                    print(f"     ✓ {field_name}: {value}")
                
                if len(found_fields) > 3:
                    print(f"     ... and {len(found_fields) - 3} more fields")
                    
                # Show reasoning if available
                if "reasoning" in data and data["reasoning"]:
                    reasoning = data["reasoning"][:100] + "..." if len(data["reasoning"]) > 100 else data["reasoning"]
                    print(f"     Reasoning: {reasoning}")
    
    # Show validation results for advanced extraction
    if "validation_results" in results:
        print(f"\n✅ Validation Results:")
        
        for category, validation in results["validation_results"].items():
            is_valid = validation.get("is_valid", False)
            val_confidence = validation.get("confidence_score", 0.0)
            issues = validation.get("issues_found", [])
            
            status = "✅ Valid" if is_valid else "⚠️ Issues Found"
            print(f"     {category.replace('_', ' ').title()}: {status} (score: {val_confidence:.2f})")
            
            if issues:
                for issue in issues[:2]:  # Show first 2 issues
                    print(f"       - {issue}")


def save_results(results: dict, output_path: str):
    """Save results to a JSON file."""
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {output_path}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")


def main():
    """Main CLI function."""
    
    parser = argparse.ArgumentParser(
        description="Vector-based Agentic AI System for Protocol Document Extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python agentic_cli.py protocol.md
  python agentic_cli.py protocol.md --categories demographics adverse_events
  python agentic_cli.py protocol.md --output results.json
  python agentic_cli.py --list-categories
        """
    )
    
    parser.add_argument(
        'file_path',
        nargs='?',
        help='Path to the protocol document to process'
    )
    
    parser.add_argument(
        '--categories', '-c',
        nargs='+',
        help='Specific categories to extract (see --list-categories)',
        default=None
    )
    
    parser.add_argument(
        '--all-categories', '-a',
        action='store_true',
        help='Extract all available categories'
    )
    
    parser.add_argument(
        '--output', '-o',
        help='Output file path for results (JSON format)'
    )
    
    parser.add_argument(
        '--list-categories',
        action='store_true',
        help='List all available extraction categories'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Minimal output (results summary only)'
    )
    
    args = parser.parse_args()
    
    # Handle list categories
    if args.list_categories:
        list_available_categories()
        return
    
    # Validate file path
    if not args.file_path:
        print("❌ Error: No file path provided. Use --help for usage information.")
        return
    
    if not os.path.exists(args.file_path):
        print(f"❌ Error: File '{args.file_path}' not found.")
        return
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return
    
    # Prepare categories
    categories = None
    if args.all_categories:
        categories = [cat.value for cat in ExtractionCategory]
    elif args.categories:
        categories = args.categories
    
    if not args.quiet:
        print("🔍 Vector-based Agentic AI Protocol Document Extraction")
        print("=" * 60)
        
        if categories:
            print(f"📋 Selected categories: {', '.join(categories)}")
        else:
            print("📋 Auto-detecting relevant categories")
        
        print(f"📄 Input file: {args.file_path}")
        
        print("🔍 Using vector-based agentic system")
    
    try:
        # Run vector-based extraction
        results = run_vector_extraction(args.file_path, categories)
        
        # Display results
        if not args.quiet:
            display_results_summary(results)
        
        # Save results if requested
        if args.output:
            save_results(results, args.output)
        elif not args.quiet:
            # Auto-save with default name
            file_stem = Path(args.file_path).stem
            default_output = f"vector_agentic_extraction_{file_stem}.json"
            save_results(results, default_output)
        
        if not args.quiet:
            print("\n🎉 Agentic extraction completed successfully!")
    
    except KeyboardInterrupt:
        print("\n⚠️ Extraction interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during extraction: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
