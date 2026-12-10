# Vasundhara Auto Parts — Intelligent Hybrid Search Optimizer

An interactive Streamlit application demonstrating the case study:
**Vasundhara Auto Parts Catalogue – Tuning Hybrid Search by Query Type: Alpha Sweeps and Reranker Gains.**

Built for **14,000 B2B dealers**, this application evaluates and demonstrates hybrid retrieval across three query types (**Exact Part Number**, **Descriptive Query**, and **Mixed Query**) using **BM25 (`rank_bm25`)**, **Dense Embeddings (`sentence-transformers`)**, **Query-Type Routing**, **Selective Cross-Encoder Reranking**, and **Stratified Validation (`scikit-learn`)**.

---

## Project Structure

```text
vasundhara_hybrid_search/
│
├── app.py                     # Main 7-page Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and usage instructions
├── .env.example               # Optional LLM API key configuration template
├── .streamlit/
│   └── config.toml            # Clean light-grey/white & blue theme
│
├── data/
│   └── sample_catalogue.csv   # 36-part demonstration automotive spare-parts catalogue
│
├── modules/
│   ├── hybrid_search.py       # Hybrid Score = alpha * Dense + (1 - alpha) * BM25
│   ├── dense_retrieval.py     # SentenceTransformer dense embeddings (+ TF-IDF fallback)
│   ├── bm25_retrieval.py      # BM25Okapi keyword/SKU retrieval
│   ├── reranker.py            # Optional Cross-Encoder reranking with latency tracking
│   ├── query_router.py        # Query-type classification & optimal alpha routing
│   ├── evaluation.py          # Recall@10, MRR, and case-study evaluation summary
│   ├── validation.py          # Stratified train/validation split & confidence intervals
│   └── llm_integration.py     # Optional env-var LLM query analysis & grounded explanations
│
└── utils/
    ├── calculations.py        # Dynamic formulas for Tasks 90.1, 90.2, and 90.3
    └── visualizations.py      # Interactive Plotly charts
```

---

## Quick Start (Local Execution)

1. **Navigate to the project directory:**
   ```bash
   cd vasundhara_hybrid_search
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On macOS / Linux
   # .venv\Scripts\activate    # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure an LLM API key:**
   The app works completely without any API key (using a deterministic local entity parser). To enable optional LLM explanations:
   ```bash
   cp .env.example .env
   # Add OPENAI_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY inside .env
   ```

5. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed in your terminal (usually `http://localhost:8501`).

---

## Application Pages

1. **Dashboard:** Scale overview (14,000 dealers, 300 labelled queries) and dynamic KPI cards synced with sidebar production traffic weights.
2. **Hybrid Search Engine:** Live interactive search over the 36-part demonstration catalogue comparing BM25-only (`α = 0.0`), Dense-only (`α = 1.0`), and Hybrid (`α ∈ [0, 1]`), with optional Cross-Encoder reranking and grounded explanations.
3. **Alpha Sweep Analysis (Task 90.1):** Dynamic Weighted Recall@10 across `α ∈ {0.0, 0.3, 0.5, 0.7, 1.0}`, identifying the best single global alpha (`0.5` under equal 1/3 traffic weights).
4. **Intelligent Query Routing (Task 90.2):** Per-type optimal routing (`Exact → 0.0`, `Descriptive → 1.0`, `Mixed → 0.5`), routing gain, and interactive Exact-to-Descriptive misrouting error simulator.
5. **Cross-Encoder Reranker (Task 90.3):** Compares No Reranker (`0.6700` MRR), Rerank All (`0.7700` MRR, `120.0 ms`), and Selective Reranking (`0.7767` MRR, `80.0 ms` under equal weights), plus live Cross-Encoder demo.
6. **Validation & Overfitting (Task 90.4):** Explains dense vs. BM25 failure modes, 95% confidence bounds on 300 queries, and a `scikit-learn` stratified train/validation split simulator.
7. **Final Recommendation:** Dynamically generated summary table and production deployment architecture.
