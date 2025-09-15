#!/usr/bin/env python3
"""
Batch Processing Script for Parse_test_outputs
Processes all .txt files in numeric folders and generates JSON extractions.
"""

import os
import sys
import json
from pathlib import Path
from vector_agentic_system import VectorAgenticCoordinator

def find_txt_files(base_folder):
    txt_files = []
    base_path = Path(base_folder)
    
    if not base_path.exists():
        print(f"❌ Error: Folder '{base_folder}' not found!")
        return txt_files
    
    for folder in base_path.iterdir():
        if folder.is_dir() and folder.name.isdigit():
            txt_files_in_folder = list(folder.glob("*.txt"))
            txt_files.extend(txt_files_in_folder)
    
    return txt_files

def process_single_file(txt_file_path, coordinator):
    try:
        print(f"🔍 Processing: {txt_file_path.name}")
        
        results = coordinator.process_file(str(txt_file_path))
        output_json = txt_file_path.parent / f"{txt_file_path.stem}_extraction.json"
        
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if "category_extractions" in results:
            total_categories = len(results["category_extractions"])
            total_fields_found = 0
            total_fields = 0
            
            for category_data in results["category_extractions"].values():
                if "fields" in category_data:
                    fields = category_data["fields"]
                    total_fields += len(fields)
                    total_fields_found += sum(1 for v in fields.values() if v is not None and v != "")
            
            overall_confidence = results.get("extraction_metadata", {}).get("overall_confidence", 0.0)
            print(f"✅ {total_categories} categories, {total_fields_found}/{total_fields} fields, confidence: {overall_confidence:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return
    
    base_folder = "Parse_test_outputs"
    
    print("🚀 Batch Processing Script for Parse_test_outputs")
    
    txt_files = find_txt_files(base_folder)
    
    if not txt_files:
        print("❌ No .txt files found in numeric folders!")
        return
    
    print(f"📋 Found {len(txt_files)} files to process")
    coordinator = VectorAgenticCoordinator()
    
    processed_count = 0
    failed_count = 0
    
    for i, txt_file in enumerate(txt_files, 1):
        print(f"\n[{i}/{len(txt_files)}]", end=" ")
        
        success = process_single_file(txt_file, coordinator)
        if success:
            processed_count += 1
        else:
            failed_count += 1
    
    print(f"\n🎉 Complete! ✅ {processed_count} success, ❌ {failed_count} failed")

if __name__ == "__main__":
    main()
