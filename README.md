# Vector-based Agentic AI Protocol Document Extraction System 🤖

A sophisticated vector-based multi-agent AI system for extracting structured information from clinical protocol documents. Uses the same proven vector database from the metadata extraction system combined with specialized agents for each category of information.

## 🚀 Key Features

### **Vector-based Multi-Agent Architecture**
- **Vector Database**: Uses the same proven vector DB system from metadata extraction
- **Document Processor**: Chunks documents and creates embeddings
- **Specialist Agents**: Expert agents for each category with targeted vector search
- **Smart Chunking**: Finds most relevant document chunks for each category

### **Key Advantages**
- 🔍 **Vector Search**: Finds the most relevant chunks for each category 
- 🚀 **No Context Limits**: Handles documents of any size efficiently
- ⚡ **Parallel Processing**: Multiple agents work simultaneously on different categories
- 🎯 **Targeted Extraction**: Each agent gets only relevant chunks for their domain
- 💰 **Cost Efficient**: Minimal API usage by sending only relevant chunks

### **Extraction Categories**

#### **Clinical Protocol Categories**
1. **Demographics** - Age, gender, population characteristics
2. **Adverse Events** - Safety monitoring, toxicity criteria
3. **Efficacy Endpoints** - Primary/secondary outcomes
4. **Inclusion Criteria** - Patient eligibility requirements
5. **Exclusion Criteria** - Patient exclusion requirements
6. **Study Design** - Trial methodology, randomization
7. **Dosing Regimen** - Drug administration protocols
8. **Safety Monitoring** - Safety assessment plans
9. **Statistical Analysis** - Statistical methods, sample size
10. **Biomarkers** - Biomarker assessments, correlative studies

#### **CRF Development Process Categories**
11. **CRF Header Information** - Study/site/subject identification, case book structure
12. **CRF Safety Modules** - Demographics, adverse events, medical history, vital signs, death reporting
13. **CRF Efficacy Modules** - Primary/secondary endpoints, QOL assessments, diagnostic tests
14. **CRF Design Process** - Design team structure, workflow, protocol analysis, key data points
15. **CRF Template Library** - Internal/EDC templates, standardization, therapeutic area customization
16. **CRF Review & Approval** - Stakeholder review, comment incorporation, final approval workflow

#### **Individual CRF Module Categories** (Detailed Module Extraction)
17. **CRF Demographic Module** - Demographic data fields, address, patient identification
18. **CRF Adverse Events Module** - AE reporting fields, severity grading, causality assessment
19. **CRF Medical History Module** - Medical history, prior therapy, surgical history documentation
20. **CRF Physical Examination Module** - Physical exam components, abnormal findings documentation
21. **CRF Vital Signs Module** - Vital signs parameters, measurement procedures, equipment
22. **CRF Concomitant Medications Module** - Medication tracking, prohibited drugs, drug interactions
23. **CRF Death Module** - Death reporting procedures, cause determination, timeline
24. **CRF Inclusion/Exclusion Module** - Eligibility checklist, screening procedures, verification

#### **Assessment and Procedure CRF Modules** (Advanced Clinical Assessments)
25. **CRF Laboratory Tests Module** - Lab parameters, reference ranges, testing frequency
26. **CRF ECG Module** - ECG procedures, parameters, timing, interpretation requirements
27. **CRF Imaging Studies Module** - Imaging modalities, frequency, assessment procedures
28. **CRF Biomarker Collection Module** - Biomarker types, collection, storage, analysis methods
29. **CRF Pharmacokinetics Module** - PK sampling, parameters, analysis methods
30. **CRF Efficacy Assessments Module** - Efficacy methods, criteria, timing, procedures
31. **CRF Response Evaluation Module** - Response criteria, progression, confirmation requirements
32. **CRF Follow-up/Survival Module** - Follow-up schedule, survival endpoints, tracking

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- OpenAI API key

### Missing Dependencies
The current codebase imports the following modules from a parent directory:
- `config.py` - Contains OPENAI_API_KEY and EXTRACTION_MODEL settings
- `vector_database.py` - VectorDatabase class for FAISS-based vector operations  
- `document_processor.py` - DocumentProcessor class for text chunking

You will need to either:
1. Create these modules based on the code's usage patterns
2. Adjust the import statements in `vector_agentic_system.py` 
3. Obtain these files from the parent project

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Set OpenAI API key
export OPENAI_API_KEY="your-api-key-here"
```

**Important:** Before running the system, ensure the missing dependencies mentioned above are resolved.

## 📖 Usage

### Command Line Interface

#### Basic Usage
```bash
# Auto-detect categories and extract
python agentic_cli.py "protocol documents/sample.md"

# Extract specific categories
python agentic_cli.py protocol.md --categories demographics adverse_events

# Extract all categories
python agentic_cli.py protocol.md --all-categories
```

#### Advanced Options
```bash
# Save to specific file
python agentic_cli.py protocol.md --output my_results.json

# Quiet mode (minimal output)
python agentic_cli.py protocol.md --quiet

# List available categories
python agentic_cli.py --list-categories
```

### Python API

#### Vector-based Agentic Extraction
```python
from vector_agentic_system import VectorAgenticCoordinator

# Create coordinator
coordinator = VectorAgenticCoordinator()

# Extract from document
results = coordinator.process_file("protocol.md")

# Access results
for category, data in results["category_extractions"].items():
    print(f"{category}: {data['confidence']:.2f} confidence")
    for field, value in data["fields"].items():
        if value:
            print(f"  {field}: {value}")
```

#### Extract Specific Categories
```python
from vector_agentic_system import VectorAgenticCoordinator

# Create coordinator
coordinator = VectorAgenticCoordinator()

# Extract with specific categories
results = coordinator.process_file(
    "protocol.md", 
    categories=["demographics", "adverse_events"]
)

# Check extraction metadata
metadata = results["extraction_metadata"]
print(f"Processed {metadata['document_chunks']} chunks")
print(f"Overall confidence: {metadata['overall_confidence']:.2f}")
```

#### Process Document Content Directly
```python
from vector_agentic_system import VectorAgenticCoordinator

# Create coordinator
coordinator = VectorAgenticCoordinator()

# Process document content string
with open("protocol.md", 'r') as f:
    content = f.read()

results = coordinator.process_document(content, ["demographics", "efficacy_endpoints"])
```

## 🏗️ Architecture

### System Overview
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Document      │    │   Vector         │    │   Specialist    │
│   Processor     │───▶│   Database       │───▶│   Agents        │
│                 │    │   (FAISS)        │    │   (Parallel)    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
   Chunking +               Embedding +               Category-specific
   Tokenization             Similarity Search         Extraction
```

### Vector-based Workflow
1. **Document Processing**: Chunk document into semantic pieces
2. **Vector Indexing**: Create embeddings and add to FAISS index
3. **Category Detection**: Auto-detect relevant categories in document
4. **Vector Search**: Each agent searches for category-relevant chunks
5. **Targeted Extraction**: Extract fields from most relevant chunks only
6. **Result Compilation**: Aggregate results with confidence scores

### Key Components
- **Document Processor**: Handles markdown processing and intelligent chunking
- **Vector Database**: FAISS-based similarity search (same as metadata extraction)
- **Specialist Agents**: Category-specific agents with targeted search queries
- **Parallel Coordinator**: Manages parallel extraction across categories

## 📊 Output Format

### Vector-based Extraction Result
```json
{
  "extraction_metadata": {
    "system_type": "vector_agentic",
    "document_chunks": 45,
    "vector_db_stats": {
      "total_chunks": 45,
      "embedding_dimension": 1536,
      "index_type": "FlatIP"
    },
    "categories_processed": ["demographics", "adverse_events"],
    "extraction_approach": "parallel",
    "overall_confidence": 0.85
  },
  "category_extractions": {
    "demographics": {
      "fields": {
        "age_range": "18-65 years",
        "gender": "all genders",
        "population_type": "adults with solid tumors",
        "sample_size": "120 patients",
        "health_status": "advanced cancer"
      },
      "confidence": 0.9,
      "source_sections": ["inclusion criteria", "study population"],
      "agent_reasoning": "Found comprehensive demographic info through vector search"
    },
    "adverse_events": {
      "fields": {
        "primary_safety_endpoint": "dose-limiting toxicity",
        "dose_limiting_toxicity": "grade 3+ non-hematologic toxicity",
        "adr_reporting": "within 24 hours for SAEs",
        "safety_monitoring_frequency": "weekly for first 4 weeks",
        "stopping_rules": "2 or more DLTs in cohort"
      },
      "confidence": 0.85,
      "source_sections": ["safety endpoints", "adverse event monitoring"],
      "agent_reasoning": "Located specific safety criteria via targeted vector search"
    }
  }
}
```

## 🔧 Configuration

### Agent Configuration
Modify agent behavior in `vector_agentic_system.py`:

```python
# Adjust LLM settings for specialist agents
self.llm = ChatOpenAI(
    model="gpt-4",
    temperature=0.2,  # Lower = more focused
    max_tokens=600    # Adjust response length
)

# Modify parallel processing
with ThreadPoolExecutor(max_workers=4) as executor:
    # Adjust max_workers based on your system capabilities
```

### Vector Search Configuration
```python
# Adjust vector search parameters
relevant_context = vector_db.get_relevant_context(
    search_queries, 
    max_chunks_per_query=3,    # More chunks = more context
    similarity_threshold=0.2   # Lower = broader search
)
```

### Category Customization
Add new categories in `vector_agentic_system.py`:

```python
class ExtractionCategory(Enum):
    # Add your custom category
    CUSTOM_CATEGORY = "custom_category"
    
# Add extraction schema
def _get_extraction_schema(self):
    schemas = {
        ExtractionCategory.CUSTOM_CATEGORY: {
            "field1": "Description of field1",
            "field2": "Description of field2"
        }
    }
```

## 🧪 Examples

### Example 1: Demographics Extraction
```bash
python agentic_cli.py protocol.md --categories demographics
```

Output:
```
📂 Demographics:
   Fields Found: 4/5
   Confidence: 0.85
   ✓ age_range: 18-65 years
   ✓ gender: all genders
   ✓ population_type: adults with cancer
   ✓ sample_size: 120 patients
```

### Example 2: Safety Analysis
```bash
python agentic_cli.py protocol.md --categories adverse_events safety_monitoring
```

Output:
```
📂 Adverse Events:
   Fields Found: 5/5
   Confidence: 0.88
   ✓ primary_safety_endpoint: dose-limiting toxicity
   ✓ dose_limiting_toxicity: grade 3+ non-hematologic toxicity
   ✓ adr_reporting: within 24 hours for SAEs

📂 Safety Monitoring:
   Fields Found: 4/5
   Confidence: 0.82
   ✓ monitoring_frequency: weekly assessments
   ✓ safety_labs: CBC, chemistry panel, LFTs
```

## 🚀 Performance

### Speed Improvements
- **Vector Search**: Much faster than full document analysis
- **Parallel Processing**: Multiple categories extracted simultaneously
- **Smart Chunking**: Only relevant chunks sent to LLM
- **No Context Limits**: Handles any document size efficiently

### Accuracy Improvements
- **Targeted Search**: Each agent gets the most relevant chunks for their category
- **Domain Expertise**: Category-specific search queries and extraction schemas
- **Proven Foundation**: Built on the same vector database that works well for metadata extraction
- **Consistent Performance**: No degradation with larger documents

## 🛠️ Extending the System

### Adding New Categories
1. Add to `ExtractionCategory` enum in `vector_agentic_system.py`
2. Define extraction schema in `_get_extraction_schema()` method
3. Add category-specific search queries in `_get_search_queries()` method
4. Update auto-detection logic in `_auto_detect_categories()` method

### Example: Adding Custom Category
```python
# 1. Add to enum
class ExtractionCategory(Enum):
    PHARMACOKINETICS = "pharmacokinetics"

# 2. Add schema
def _get_extraction_schema(self):
    schemas = {
        ExtractionCategory.PHARMACOKINETICS: {
            "pk_sampling": "PK sampling schedule",
            "pk_parameters": "PK parameters measured",
            "pk_analysis": "PK analysis methods"
        }
    }

# 3. Add search queries
def _get_search_queries(self):
    query_map = {
        ExtractionCategory.PHARMACOKINETICS: [
            "pharmacokinetic PK sampling",
            "PK parameters Cmax AUC",
            "plasma concentration analysis"
        ]
    }
```

### Modifying Vector Search Parameters
```python
# Adjust similarity threshold for broader/narrower search
relevant_context = vector_db.get_relevant_context(
    search_queries, 
    max_chunks_per_query=5,     # More chunks for better context
    similarity_threshold=0.15   # Lower threshold for broader search
)
```

## 📝 Notes

- **API Efficiency**: Uses proven vector search to minimize API calls and costs
- **Document Size**: No limits - handles documents of any size through intelligent chunking
- **Vector Database**: Reuses the same FAISS-based system from metadata extraction
- **Memory Usage**: Efficient memory usage with automatic cleanup after processing
- **Error Handling**: Robust error handling with graceful fallbacks

## 🤝 Contributing

The vector-based agentic system is designed to be extensible. Areas for contribution:
- New extraction categories with domain-specific search queries
- Improved vector search strategies and similarity thresholds
- Enhanced category auto-detection algorithms
- Performance optimizations for large document processing
- Better extraction schemas and field definitions

## 📄 License

Same as parent project - see main README.md for details.
