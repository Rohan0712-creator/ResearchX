# ResearchX
### AI Research Intelligence & Reproducibility Engine

**Turning scientific literature into searchable, structured, and evidence-backed knowledge.**

Research papers contain valuable scientific knowledge, but finding relevant information across multiple documents, understanding different methodologies, and validating research findings can be time-consuming.

ResearchX is an AI-powered research intelligence system designed to address this problem. It combines document processing, semantic search, hybrid information retrieval, and quantitative evaluation to make scientific literature easier to explore and analyze.

The long-term goal is to move beyond conventional document-based question answering and create a system capable of understanding relationships between research findings, comparing scientific approaches, and supporting reproducibility analysis.

---

## The Problem

Scientific literature is growing rapidly, but extracting useful knowledge from it remains challenging.

Some common limitations include:

- Keyword-based search often misses relevant information when different terminology is used to express similar concepts.
- Standalone semantic retrieval may retrieve contextually similar passages without matching important technical terms.
- Research information is distributed across different sections, documents, methodologies, and experimental results.
- Comparing findings and identifying limitations across multiple papers requires significant manual effort.
- Retrieval systems need measurable evaluation rather than relying only on subjective answer quality.

ResearchX approaches these challenges through an integrated research retrieval and analysis pipeline.

## Our Approach

Instead of relying on a basic LLM chatbot, ResearchX focuses on the engineering behind reliable research intelligence.

The system follows a document-to-knowledge workflow:

1. **Document ingestion:** Extract scientific content from research PDFs.
2. **Text processing:** Organize extracted content into structured, meaningful chunks.
3. **Semantic representation:** Convert text into dense vector embeddings using Sentence Transformers.
4. **Vector indexing:** Store document representations in ChromaDB for efficient similarity search.
5. **Hybrid retrieval:** Combine semantic vector search with BM25 lexical retrieval.
6. **Retrieval evaluation:** Measure relevance and ranking quality through benchmark-driven experiments.
7. **Research intelligence:** Extend retrieved evidence into structured analysis, cross-paper comparison, and reproducibility insights.

## System Architecture

```mermaid
flowchart TD
    A[Research Papers - PDF] --> B[PDF Ingestion]
    B --> C[Text Extraction]
    C --> D[Structured Chunking]
    D --> E[Sentence Transformers]
    E --> F[ChromaDB Vector Store]
    D --> G[BM25 Index]
    H[Research Query] --> I[Hybrid Retrieval]
    F --> I
    G --> I
    I --> J[Retrieved Research Evidence]
    J --> K[Evaluation and Analysis]
    K --> L[Research Intelligence Layer]
```

## Technical Implementation

### 1. Document Processing Pipeline
- PDF text extraction using PyMuPDF.
- Structured text segmentation for research documents.
- Metadata preservation for document and section identification.
- Chunk-level organization for downstream retrieval.

### 2. Semantic Embedding and Vector Storage
- Sentence Transformers for dense text representations.
- `all-MiniLM-L6-v2` embedding model.
- 384-dimensional embedding vectors.
- ChromaDB for persistent vector storage.
- Cosine similarity for semantic retrieval.

### 3. Hybrid Information Retrieval
A major engineering challenge in research discovery is balancing semantic relevance with exact technical terminology.

ResearchX combines:
- Dense retrieval for contextual and semantic similarity.
- BM25 for lexical relevance and exact terminology matching.
- A common retrieval evaluation framework for assessing ranking effectiveness.

### 4. Retrieval Evaluation
Rather than judging search quality only by manually inspecting results, ResearchX uses a benchmark-driven evaluation approach.

Evaluation metrics:
- **Precision@K:** Measures the proportion of retrieved results that are relevant.
- **Recall@K:** Measures how many relevant documents are successfully retrieved.
- **MRR:** Measures how highly the first relevant result is ranked.
- **nDCG:** Evaluates ranking quality while considering the positions of relevant results.

A 41-query retrieval benchmark is used for systematic testing and failure analysis.

### Initial Evaluation Results

| Metric | Result |
|---|---:|
| Precision@5 | 0.1714 |
| Recall@5 | 0.8095 |
| MRR | 0.6008 |
| nDCG@5 | 0.6490 |

*These are benchmark results from the current retrieval experiments on the Transformer research-paper dataset, not claims of universal system performance.*

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| PDF processing | PyMuPDF |
| Embedding model | Sentence Transformers |
| Vector database | ChromaDB |
| Retrieval | Dense Search + BM25 |
| Numerical processing | NumPy |
| API framework | FastAPI (planned integration) |
| Testing | Pytest |
| Code quality | Ruff |
| Version control | Git and GitHub |

## Project Roadmap

ResearchX is being developed incrementally, with retrieval reliability as the foundation for more advanced research intelligence capabilities.

- [x] Research paper PDF ingestion
- [x] Structured text chunking
- [x] Semantic embedding generation
- [x] Persistent vector storage with ChromaDB
- [x] Semantic retrieval
- [x] BM25-based lexical retrieval
- [x] Hybrid retrieval pipeline
- [x] Retrieval benchmark and failure analysis
- [ ] Retrieval reranking and further optimization
- [ ] Evidence-grounded research question answering
- [ ] Source attribution and page-level citations
- [ ] Structured scientific information extraction
- [ ] Multi-paper methodology and results comparison
- [ ] Research limitation and gap analysis
- [ ] Reproducibility assessment
- [ ] FastAPI service integration
- [ ] Interactive research analysis interface
- [ ] End-to-end testing and deployment

## Current Development Status

ResearchX is an actively evolving engineering project. Its document processing, semantic indexing, hybrid retrieval, and evaluation foundations are implemented.

The current development focus is improving retrieval reliability and extending the system toward evidence-grounded scientific analysis.

## Why ResearchX?

The motivation behind ResearchX is simple: finding a research paper is only the first step. Understanding what researchers actually did, how their results compare, what limitations remain, and whether their experiments can be reproduced is a much larger challenge.

ResearchX aims to bring these stages into one integrated workflow.

---

**Project:** ResearchX  
**Category:** AI / Machine Learning / Information Retrieval  
**Status:** In Progress  
**Repository:** [GitHub Repository](https://github.com/Rohan0712-creator/ResearchX)

