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
        "vital_signs": "Blood pressure, pulse, temperature, respiratory rate, etc.",
        "concomitant_medications": "Prohibited/allowed medications, restrictions, interactions",
        "medical_history": "Prior conditions, surgical history, disease history, substance use",
        "laboratory_tests": "CBC, chemistry, liver/renal function, urinalysis, coagulation",
        "pharmacokinetics": "PK sampling schedule, Cmax, AUC, drug concentration levels",
        "ecg": "ECG type, timing, QT/QTc monitoring, parameters, abnormalities"
    }
    
    for i, (category, description) in enumerate(category_descriptions.items(), 1):
        print(f"{i:2}. {category.replace('_', ' ').title():<25} - {description}")
    
    print("\nExample usage:")
    print("  python agentic_cli.py protocol.md --categories demographics adverse_events")
    print("  python agentic_cli.py protocol.md --all-categories")
    print("  python agentic_cli.py protocol.md --output results.json")


def run_vector_extraction(file_path: str, categories: list = None, save_vdb_path: str = None):
    """Run vector-based agentic extraction and optionally persist the vector DB locally."""
    
    print(f"🔍 Running Vector-based Agentic Extraction on: {Path(file_path).name}")
    print("-" * 60)
    
    coordinator = VectorAgenticCoordinator()
    results = coordinator.process_file(file_path, categories)
    
    if save_vdb_path:
        try:
            coordinator.vector_db.save(save_vdb_path)
            print(f"💾 Vector DB saved to: {save_vdb_path}")
        except Exception as e:
            print(f"❌ Failed to save vector DB: {e}")
    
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
                confidence = data.get("confidence", 0.0)
                print(f"     Confidence: {confidence:.2f}")

                # Special formatting for AE/ConMed Q&A agent output (show full answers)
                if category in ("adverse_events", "concomitant_medications") and isinstance(fields, dict) and "qa" in fields:
                    qa_list = fields.get("qa", [])
                    for item in qa_list:
                        print(f"     - Q: {item.get('question', '')}")
                        print(f"       A: {item.get('answer', '')}")
                        if item.get('sources'):
                            print(f"       Sources: {', '.join(item.get('sources', []))}")
                        print(f"       (conf: {item.get('confidence', 0.0):.2f})")
                else:
                    found_fields = [k for k, v in fields.items() if v is not None and v != ""]
                    total_fields = len(fields)
                    print(f"     Fields Found: {len(found_fields)}/{total_fields}")
                    for field_name in found_fields[:3]:
                        value = fields[field_name]
                        if isinstance(value, str) and len(value) > 60:
                            value = value[:60] + "..."
                        print(f"     ✓ {field_name}: {value}")
                    if len(found_fields) > 3:
                        print(f"     ... and {len(found_fields) - 3} more fields")
    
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
        '--save-vdb',
        help='Directory to save the vector database (FAISS index and chunks)'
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
        results = run_vector_extraction(args.file_path, categories, save_vdb_path=args.save_vdb)
        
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
