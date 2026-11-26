# Transformer-Based Semantic Retrieval System

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Best MRR](https://img.shields.io/badge/Best%20MRR-0.904-4CAF50?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-20%2F20%20Passing-4CAF50?style=for-the-badge)

---

**A comparative study of keyword, static-embedding, and transformer-based retrieval — and how the winning retriever powers a Retrieval-Augmented Generation (RAG) system.**

This project implements, evaluates, and visually explains three generations of information-retrieval technology — **BM25** (sparse keyword search), **Word2Vec** (static embeddings), and a **Transformer** (contextual sentence embeddings) — on the [BEIR](https://github.com/beir-cellar/beir) benchmark's **Natural Questions (NQ)** dataset, and wires the strongest retriever into a working, interactive **RAG** demo built with Streamlit and OpenAI.

> A full written analysis — Executive Summary, Problem Statement, Architecture, embedding-space analysis, value statement, limitations, and future work — is available in [`Semantic_Retrieval_System_Report.pdf`](./Semantic_Retrieval_System_Report.pdf).

---

## Table of Contents

1. [Overview](#overview)
2. [Key Results](#key-results)
3. [Architecture](#architecture)
4. [Project Structure](#project-structure)
5. [Dataset](#dataset)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Embedding Space Visualization](#embedding-space-visualization)
9. [How Retrieval Powers the RAG System](#how-retrieval-powers-the-rag-system)
10. [Testing](#testing)
11. [Limitations](#limitations)
12. [Future Work](#future-work)
13. [References](#references)

---

## Overview

Modern AI assistants need to answer questions about private, fast-changing, or domain-specific documents that a large language model was never trained on. **Retrieval-Augmented Generation (RAG)** solves this by first *retrieving* the passages most relevant to a question, then *generating* an answer grounded in that retrieved text — and the entire system's reliability hinges on the quality of that first retrieval step.

This project builds that retrieval step three different ways, evaluates all three under identical conditions, and demonstrates the result inside a real RAG application:

- **`BM25Retriever`** — classic sparse keyword search (`rank_bm25` / Okapi BM25)
- **`Word2VecRetriever`** — static word embeddings trained on the corpus (`gensim`), with an automated hyperparameter search
- **`TransformerRetriever`** — contextual sentence embeddings (`sentence-transformers`, `all-MiniLM-L6-v2`) with cosine-similarity search
- A shared **`Evaluator`** implementing `Recall@k`, `Precision@k`, and `MRR` from first principles
- **PCA + t-SNE** visualizations of the transformer's embedding space
- A working **Streamlit + OpenAI RAG demo** that lets you swap retrievers live and see how retrieval quality changes the final generated answer

## Key Results

Evaluated on a shared, randomly sampled subset of BEIR/Natural Questions (**2,440 documents**, **2,000 queries**, **2,000 query–document relevance judgments**, drawn from the full 2,681,468-document / 3,452-query NQ test split):

| Method | Recall@1 | Recall@5 | Recall@10 | Precision@5 | MRR |
|---|:---:|:---:|:---:|:---:|:---:|
| **BM25** (keywords) | 0.533 | 0.727 | 0.774 | 0.175 | 0.674 |
| **Word2Vec** (static) | 0.551 | 0.770 | 0.814 | 0.189 | 0.699 |
| **Transformer** (contextual, MiniLM-L6-v2) | **0.776** | **0.930** | **0.950** | **0.226** | **0.904** |

The transformer retriever improves MRR by **~34% relative to BM25** and **~29% relative to Word2Vec**, confirming that contextual sentence embeddings meaningfully outperform both sparse keyword matching and static word-vector averaging on naturally phrased questions.

A supplementary deep-dive comparing three sentence-transformer models on the same sample shows this is a conservative result rather than a ceiling — **MPNet-base** reaches an even higher **MRR of 0.930**, while **BGE-small** performs roughly on par with MiniLM (MRR 0.900).

*(See [`unified_retrieval_comparison.ipynb`](./notebooks/unified_retrieval_comparison.ipynb) for the full evaluation, charts, and embedding-space visualizations behind these numbers.)*

## Architecture

The system is organized into four layers — **Data → Retrieval → Evaluation/Analysis → Application** — each depending only on the layer beneath it. Every retriever implements the same `build_index()` / `retrieve()` interface, which is what allows BM25, Word2Vec, and the Transformer to be swapped interchangeably into the evaluator, the comparison notebook, and the Streamlit RAG app without any retriever-specific glue code.

```mermaid
flowchart TD
    subgraph DATA["🗂️ DATA LAYER"]
        direction TB
        A1["BEIR / Natural Questions<br/>Full: 2.68M docs · 3,452 queries"]
        A2["data_loader.py<br/>Sampling + Preprocessing"]
        A3[("Corpus • Queries • Qrels<br/>Sampled: 2,440 docs · 2,000 queries")]
    end

    subgraph RETRIEVAL["🔍 RETRIEVAL LAYER"]
        direction TB
        B1["BM25Retriever<br/>Sparse Keyword Search (rank_bm25)"]
        B2["Word2VecRetriever<br/>Static Word Embeddings (gensim)"]
        B3["TransformerRetriever<br/>Contextual Embeddings (sentence-transformers)"]
    end

    subgraph EVAL["📊 EVALUATION & ANALYSIS LAYER"]
        direction TB
        C1["Evaluator<br/>Recall@k • Precision@k • MRR"]
        C2["unified_retrieval_comparison.ipynb<br/>Side-by-Side Benchmark"]
        C3["PCA + t-SNE<br/>Embedding Space Visualization"]
    end

    subgraph APP["💬 APPLICATION LAYER"]
        direction TB
        D1["Streamlit App<br/>app.py — retriever picker + live query"]
        D2["RAG System<br/>rag_system.py + OpenAI Chat Model"]
        D3(["Grounded, Context-Aware Answer"])
    end

    A1 --> A2 --> A3
    A3 --> B1
    A3 --> B2
    A3 --> B3

    B1 --> C1
    B2 --> C1
    B3 --> C1
    C1 --> C2
    B3 --> C3

    B1 --> D1
    B2 --> D1
    B3 --> D1
    D1 --> D2 --> D3

    classDef dataStyle fill:#cfe8ff,stroke:#1f6fb2,stroke-width:2px,color:#08306b,font-weight:bold
    classDef retrievalStyle fill:#d9f2d9,stroke:#2e8b2e,stroke-width:2px,color:#0b3d0b,font-weight:bold
    classDef evalStyle fill:#ffe8cc,stroke:#e08e00,stroke-width:2px,color:#663d00,font-weight:bold
    classDef appStyle fill:#f9d6e8,stroke:#c2185b,stroke-width:2px,color:#590828,font-weight:bold

    class A1,A2,A3 dataStyle
    class B1,B2,B3 retrievalStyle
    class C1,C2,C3 evalStyle
    class D1,D2,D3 appStyle

    style DATA fill:#eaf4ff,stroke:#1f6fb2,stroke-width:2px
    style RETRIEVAL fill:#eefbea,stroke:#2e8b2e,stroke-width:2px
    style EVAL fill:#fff6ea,stroke:#e08e00,stroke-width:2px
    style APP fill:#fdeef5,stroke:#c2185b,stroke-width:2px
```

**Reading the diagram:** raw NQ data flows through the sampling/preprocessing step into a shared `(corpus, queries, qrels)` tuple (blue). That tuple feeds all three retrievers (green), which are benchmarked by a shared evaluator and visualized in the comparison notebook (orange). The same three retrievers also power the interactive Streamlit + RAG application (pink), which is the system's real-world deployment target.

## Project Structure

```
semantic-rag-benchmark/
├── README.md                                  # Project overview, benchmark results, and setup guide
├── LICENSE                                    # MIT License
├── Semantic_Retrieval_System_Report.pdf       # Full written report (13 sections + figures)
├── architecture_diagram_preview.png           # System architecture diagram
└── starter/
    ├── requirements.txt                       # All Python dependencies
    ├── src/                                   # Core retrieval modules
    │   ├── data_loader.py                     # BEIR/Natural Questions loader + sampler
    │   ├── bm25_retriever.py                  # BM25 keyword retriever
    │   ├── word2vec_retriever.py              # Word2Vec static-embedding retriever + tuner
    │   ├── transformer_retriever.py           # Transformer semantic retriever
    │   ├── evaluator.py                       # Recall@k / Precision@k / MRR (from scratch)
    │   └── utils.py                           # Shared preprocessing, timing, logging helpers
    ├── tests/                                 # Unit test suite (20/20 passing)
    │   ├── test_bm25_retriever.py
    │   ├── test_word2vec_retriever.py
    │   ├── test_transformer_retriever.py
    │   ├── test_evaluator.py
    │   └── test_results/                      # Logged metrics per test run (JSON)
    ├── notebooks/
    │   └── unified_retrieval_comparison.ipynb # Full benchmark, charts, PCA/t-SNE, RAG write-up
    └── streamlit/                             # Interactive RAG demo application
        ├── app.py                             # Retriever picker + live query UI
        ├── rag_system.py                      # Retrieval → prompt → OpenAI generation
        ├── demo_data.py                       # Small illustrative demo corpus
        └── .env.example                       # OpenAI API key template
```

## Dataset

This project uses **[BEIR](https://github.com/beir-cellar/beir)'s Natural Questions (NQ)** split — real, anonymized Google search queries paired with Wikipedia passages and human-annotated relevance judgments. Using a credible, external, zero-shot IR benchmark (rather than a hand-picked or synthetic dataset) means the comparison reflects how each retrieval method performs on realistic questions, not on examples engineered to favor any one approach.

| | Full NQ (test split) | Sampled for this evaluation |
|---|:---:|:---:|
| Documents | 2,681,468 | 2,440 |
| Queries | 3,452 | 2,000 |
| Query–document relevance pairs | — | 2,000 |

Sampling is seeded and configurable in `data_loader.py` (`query_sample_size`), so the same evaluation can be re-run at full scale or shrunk to ~100 queries for fast iteration.

## Installation

```bash
# 1. Clone / unzip the project and enter it
cd project/starter

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies (torch auto-detects CUDA if available)
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, ~2 GB free disk space for the NQ dataset cache, and either a CPU (works fine, ~25–50 min for a full notebook run) or a CUDA-enabled GPU (significantly faster transformer encoding).

## Usage

### Run the test suite

```bash
python -m pytest tests/ -v
```

### Run the full benchmark notebook

```bash
jupyter lab notebooks/unified_retrieval_comparison.ipynb
```

This loads the shared NQ sample once, builds and evaluates all three retrievers, renders the comparison charts, PCA/t-SNE embedding visualizations, and the deep-dive transformer-model comparison.

### Launch the interactive RAG demo

```bash
cd streamlit
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
streamlit run app.py
```

Pick a retriever, submit a query, and see both the retrieved passages and the final LLM-generated answer they produce.

## Embedding Space Visualization

To make "the transformer captures semantic meaning" concrete rather than an abstract claim, the notebook projects the transformer's 384-dimensional embeddings down to 2D using two complementary techniques:

- **PCA** — linear, deterministic, and quantifiable (the first two components captured **5.52%** of total variance in this run), but can understate how cleanly high-dimensional clusters are actually separated.
- **t-SNE** — nonlinear, and much better at preserving local neighborhoods, revealing tighter topic clusters at the cost of not preserving true global distances.

Plotted side by side over the same sampled documents and queries, both views show the same qualitative story: queries consistently land inside or near the cluster of documents that answer them — the exact geometric property that `retrieve()` exploits via cosine similarity.

## How Retrieval Powers the RAG System

Retrieval-Augmented Generation splits question-answering into two stages: **retrieval** (find the relevant passages) and **generation** (write an answer grounded in them). This project's retriever is the entire first stage — `rag_system.py` takes the retriever's top-k passages, inserts them into a prompt template, and sends that grounded context to an OpenAI chat model.

This is the same pattern used by production systems like **Perplexity** (retrieves live web pages before answering), **GitHub Copilot** (retrieves relevant code from your repo before suggesting), and **ChatGPT's file/browsing features** (retrieves uploaded/webpage chunks before generating). Because the generator can only be as accurate as the passages it's given, the retrieval-quality comparison in this project — BM25 vs. Word2Vec vs. Transformer — is the single most consequential design decision in the whole RAG pipeline.

## Testing

All core logic is covered by an automated test suite:

```bash
python -m pytest tests/ -v
```

| Test file | Status |
|---|:---:|
| `test_bm25_retriever.py` | ✅ 5/5 passing |
| `test_evaluator.py` | ✅ 5/5 passing |
| `test_word2vec_retriever.py` | ✅ 5/5 passing |
| `test_transformer_retriever.py` | ✅ 5/5 passing (requires internet access to download the model on first run) |

## Limitations

- Evaluation runs on a **sampled** subset of NQ (2,000 queries / 2,440 docs), not the full 2.68M-document corpus.
- The Word2Vec model is trained from scratch on this project's small sample, which understates how it would perform pretrained on a web-scale corpus.
- Both Word2Vec (mean-pooling) and the transformer (single fixed-length vector per passage) compress away some document structure — a known limitation relative to multi-vector / late-interaction retrieval.
- Retrieval quality is evaluated in isolation; the generated RAG answers themselves are not scored for faithfulness or correctness in this project.
- Results reflect one embedding model family (MiniLM) at benchmark scale on one domain (Wikipedia/NQ) — see the deep-dive comparison and the full report for how larger models (MPNet-base) shift these numbers further.

*(Full discussion in the [written report](./Semantic_Retrieval_System_Report.pdf), Section 11.)*

## Future Work

- Scale evaluation to the full NQ corpus and additional BEIR domains (finance, biomedical, fact-checking).
- Add a FAISS approximate-nearest-neighbor index so the transformer retriever scales past benchmark size.
- Add hybrid retrieval (BM25 + transformer score fusion, or cross-encoder reranking).
- Fine-tune or domain-adapt the embedding model on real company documents and query logs.
- Add end-to-end RAG evaluation (answer faithfulness/correctness), e.g. via RAGAS-style LLM-as-judge scoring.
- Track experiments (configs, datasets, metrics) automatically with a tool like MLflow or Weights & Biases.

*(Full discussion in the [written report](./Semantic_Retrieval_System_Report.pdf), Section 12.)*

## References

1. Kwiatkowski, T. et al. (2019). *Natural Questions: A Benchmark for Question Answering Research.* TACL.
2. Thakur, N. et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models.* NeurIPS Datasets & Benchmarks.
3. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
4. Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781.
5. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
6. Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
7. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
8. Van der Maaten, L., & Hinton, G. (2008). *Visualizing Data using t-SNE.* JMLR.
9. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
10. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale Similarity Search with GPUs.* IEEE Big Data.

*(Full 16-source reference list in the [written report](./Semantic_Retrieval_System_Report.pdf), Section 13.)*

---

<p align="center"><sub>Built as an end-to-end case study in retrieval system design: classical IR → static neural embeddings → contextual transformers → applied RAG deployment.</sub></p>
