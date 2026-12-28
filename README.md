# 🌿 Chat-ISV: Intelligent Q & A System for VOCs in the Iron and Steel Industry

[![Gradio](https://img.shields.io/badge/Gradio-6.9.0-blue?logo=gradio)](https://gradio.app)
[![LangChain](https://img.shields.io/badge/LangChain-0.2.16-green?logo=langchain)](https://python.langchain.com)
[![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-orange?logo=neo4j)](https://neo4j.com)

**Chat-ISV** is an intelligent question-answering system specifically designed for the iron and steel industry, focusing on **Volatile Organic Compounds (VOCs)** emission sources, control technologies, and regulatory compliance. It combines **knowledge graph reasoning**, **vector retrieval**, and **LLM-powered synthesis** to provide authoritative, traceable answers.

<p align="center">
  <img src="https://img.shields.io/badge/Architecture-3-Tier-blue" alt="3-Tier Architecture">
  <img src="https://img.shields.io/badge/Features-Knowledge%20Graph%20%2B%20Vector%20DB-green" alt="Hybrid RAG">
</p>

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| **Neo4j Knowledge Graph** | Industry-specific VOC graph with 9 domain-entity types, 14 semantic relationship types, and chunk-level provenance links |
| **3-Tier Hybrid RAG** | Graph RAG → Local Vector DB (FAISS/BGE) → Wikipedia fallback for robust recall |
| **Dynamic Subgraph Visualization** | PyVis-powered interactive network visualization showing 1st-degree relations |
| **Smart Query Translation** | LLM-powered Cypher query generation with domain-specific rules (fuzzy matching, type casting, context isolation) |
| **Context-Aware Conversations** | Multi-turn support with previous context preservation |
| **Professional Answer Synthesis** | Engineering-focused LLM prompts for authoritative, unit-preserving, hierarchical responses |

---

## 🏗️ Architecture

### 3-Tier Retrieval Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              User Question                                   │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Tier 1: Neo4j Knowledge Graph RAG                      │
│  • Graph schema-aware Cypher generation                                      │
│  • Fuzzy matching (toLower/toString) for robust entity retrieval            │
│  • Dynamic subgraph visualization via PyVis                                  │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                  No results found?  │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              Tier 2: Local Vector Database (FAISS + BGE)                   │
│  • High-dimensional semantic search (8 retrievals)                           │
│  • Local embedding model (CPU mode supported)                                │
│  • LLM-based relevance filtering                                             │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                  No relevant docs?  │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   Tier 3: Wikipedia API Fallback                           │
│  • Global knowledge coverage for common VOCs concepts                        │
│  • Summarization for concise answers                                         │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Knowledge Graph Schema

**Entity Types (9):**
- `Process` - Industrial processes (sintering, coking, annealing, etc.)
- `EmissionSource` - Emission sources within processes
- `VOCSpecies` - Specific volatile organic compounds (CH4, benzene, toluene, etc.)
- `ControlTech` - Control technologies (RTO, SCR, activated carbon, etc.)
- `Method` - Measurement/observation methods
- `Regulation` - Environmental regulations
- `Factor`, `Mechanism`, `Scenario` - Supporting technical concepts

**Semantic Relationship Types (14):**
- `EMITS`, `PARTICIPATES_IN`, `INFLUENCED_BY`, `MEASURED_BY`
- `INFERRED_CONTROLLED_BY`, `CONTRIBUTES_TO`, `CONTROLLED_BY`
- `CO_OCCURS_IN_SENTENCE`, `CORRELATES_WITH`, `REGULATED_BY`
- `OCCURS_UNDER`, `BELONGS_TO`, `CO_OCCURS_IN_PARAGRAPH`, `COMPARED_TO`

The provenance layer uses `MENTIONS` links from source `Chunk` nodes to extracted
entities. Relation provenance is recorded separately as explicit, model-inferred,
heuristic, or rule-inferred.

---

## Experimental Configuration Codes

The data files, run logs, and scripts retain the internal configuration codes used
during evaluation. The following table maps each code to the configuration name
used in the manuscript and Supporting Information.

| Repository code(s) | Manuscript / SI name | Description |
|---|---|---|
| `C1`, `C1_original` | Complete three-tier cascade | Graph-first cascade with local vector and Wikipedia fallback |
| `C1_VF` | Vector-first cascade | Three-tier cascade with reversed vector-first routing |
| `C2` | Graph-only retrieval | Neo4j knowledge-graph retrieval without fallback |
| `C3` | Graph-plus-vector retrieval | Graph retrieval followed by local vector retrieval |
| `C4` | Vector-only retrieval | Local vector retrieval only |
| `C3_Wiki` | Graph-plus-vector retrieval with nested Wikipedia fallback | Graph-plus-vector configuration with Wikipedia fallback for unanswered questions |
| `B1` | Same-corpus vector RAG | Vanilla vector RAG over the shared literature corpus |
| `B1_cost` | Cost-matched vector RAG | Vector RAG with an increased context budget matched to the complete cascade |
| `GraphRAG` | GraphRAG local search | Microsoft GraphRAG local-search baseline |
| `ToG` | Think-on-Graph | Bounded graph-exploration baseline |
| `G_Retriever_style_zero_shot` | G-Retriever-inspired baseline | Zero-shot proxy using entity-centered subgraph serialization |
| `KG_prompting_style` | KG-prompting-inspired baseline | Triple-context baseline using related entities and semantic triples |
| `G1`, `G1_Explicit_only` | Explicit-evidence-only graph | Component ablation using explicit relations only |
| `G2`, `G2_No_Chunk_MENTIONS` | No-`Chunk` condition | Component ablation removing `Chunk` nodes and `MENTIONS` links |
| `G3`, `G3_Exact_name` | Literal exact-name ingestion | Component ablation replacing alias-based entity resolution with exact-name matching |
| `G4`, `G4_No_provenance_context` | Provenance removed from context | Component ablation removing source provenance from the answer context |
| `LLM`, `evaluation_results_LLM.csv` | No-retrieval GPT-4o-mini baseline | Baseline answering without external retrieved context |

For example, `C1_original_evaluation_results.csv` is the per-question result file for
the complete three-tier cascade, `C2_evaluation_results.csv` is for graph-only
retrieval, and `G1_Explicit_only_evaluation_results.csv` is for the
explicit-evidence-only graph ablation.

---

## 📋 Prerequisites

### System Requirements

- **Python**: 3.9+
- **Neo4j**: 4.4+ (for knowledge graph)
- **OpenAI API**: GPT-4o-mini or compatible (for query generation & answer synthesis)

### Python Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Data Processing Pipeline

This project follows a modular design with three sequential steps:

#### 1. PDF Information Extraction (`get_data_fromPDF/`)

Extract entities and relations from PDF documents:

```bash
cd get_data_fromPDF
# 1. Copy config.example.json to config.json and set your API key and input directory
# 2. Place PDF files in the input directory
python llm_extra_pdf.py
```

Output is JSONL format containing extracted entities, relations, and evidence text.

#### 2. Knowledge Graph Construction (`data_to_kg/`)

Import extracted data into Neo4j:

```bash
cd data_to_kg
# Configure Neo4j and the extracted JSONL path through environment variables
python to_4demo.py
```

#### 3. Vector Database Construction (Optional)

Build local vector retrieval with FAISS:

```python
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader

# Load documents
loader = TextLoader("path/to/documents")
documents = loader.load()

# Create embeddings
hf_embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# The released index is stored in test_data/env_faiss_index and can also be rebuilt locally
faiss = FAISS.from_documents(documents, hf_embeddings)
faiss.save_local("test_data/env_faiss_index")
```

---

## 🔧 Configuration

### LLM API Config (`get_data_fromPDF/config.json`)

Copy `get_data_fromPDF/config.example.json` to `get_data_fromPDF/config.json`
and replace the placeholder values with your own settings. Do not commit the
populated configuration file.

### Neo4j Configuration

The ingestion and evaluation scripts read connection settings from environment
variables:

```bash
NEO4J_URI="bolt://localhost:7687"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="your-password"
NEO4J_DATABASE="neo4j"
JSONL_PATH="data/llmpdf_extracted.clean.jsonl"
```

Never place credentials directly in source files, logs, notebooks, or commits.

### Cypher Query Rules

Key rules embedded in prompts:

1. **Strict relationship types only** - No invented relation types
2. **Fuzzy matching** - Use `toLower(toString(n.name)) CONTAINS`
3. **Avoid over-constraining** - Don't chain multiple AND conditions on names
4. **Clean output** - Return only name and details, not entire nodes
5. **Single statement** - Exactly one Cypher query per request
6. **Context isolation** - Ignore "--- PREVIOUS CONTEXT ---" in queries

---

## 📂 Project Structure

```
Chat-ISV/
├── data_to_kg/                # Knowledge Graph Construction
│   └── to_4demo.py           # Neo4j data ingestion script
├── get_data_fromPDF/          # PDF Information Extraction
│   ├── llm_extra_pdf.py      # PDF extraction + LLM entity-relation extraction
│   ├── prompts.py            # LLM extraction prompts
│   └── config.example.json   # Configuration template
├── test_data/                 # Frozen evaluation data
│   ├── comparison-experiment-data/
│   ├── component-level-ablation-experiment-data/
│   ├── hierarchical-ablation-experiment-data/
│   ├── question-type-analysis/
│   ├── external30_all_system_answers.csv
│   ├── evaluation_results_LLM.csv
│   ├── GT.csv
│   ├── KG-evaluation_results.csv
│   └── Visualization of scoring.py
├── text_code/                 # Evaluation and ablation code
│   ├── comparison-experiment-code/
│   ├── component-level-ablation-experiment-code/
│   └── hierarchical-ablation-experiment-code/
├── text_record/               # Interaction and experiment logs
│   ├── text.log
│   ├── comparison-experiment-logs/
│   ├── component-level-ablation-experiment-logs/
│   └── hierarchical-ablation-experiment-logs/
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Data, Code, and Logs

- `test_data/` contains the frozen per-question answers, four-expert ratings,
  automatic metrics, token counts, runtime records, route labels, and
  statistical comparison inputs used in the manuscript and Supporting
  Information. The main benchmark and the external 30-question evaluation are
  stored separately; the post-hoc natural-language multi-hop supplement is in
  `test_data/question-type-analysis/`.
- `text_code/` contains the reference implementation and scripts for the
  controlled comparison, retrieval-tier ablations, graph-construction component
  ablations, and supplementary graph-context baselines. These are research
  scripts; configure model endpoints, Neo4j, and local corpus resources through
  environment variables.
- `text_record/` contains the interaction log `text.log` and per-question JSONL
  run logs for the reported experiments. Paths, credentials, and non-English
  annotations have been removed from the public snapshot. Reconciled logs (when
  present in the broader release package) are derived, data-bound copies that
  retain the original record, whereas the JSONL files here are the finalized
  run records.
- The released FAISS vector index (`test_data/env_faiss_index/index.faiss` and
  `index.pkl`) is retained for reproducibility. Neo4j dumps and paper full
  texts are intentionally excluded. The vector index can also be rebuilt from
  the licensed source corpus using the embedding model specified above.

## 🎨 Customization

### Adding New Entity Types

1. Update `ENTITY_LABELS` in `data_to_kg/to_4demo.py`
2. Update output schema in `get_data_fromPDF/prompts.py`
3. Update color map in visualization (if needed)

### Modifying Retrieval Strategy

- Adjust `top_k` in graph query
- Change vector search k value
- Modify Wikipedia fallback logic

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| Graph connection failed | Verify Neo4J_URI, username, password; check database exists |
| Vector DB load failed | Ensure `index.faiss` and `index.pkl` exist in specified path |
| API key validation error | Key must start with "sk-"; check base_url for compatible APIs |
| No results in graph tier | Try more general terms; verify graph schema matches queries |
| Slow responses | Consider GPU for embeddings; adjust temperature parameter |

---

