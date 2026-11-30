# KanunKhata Local LLM & RAG Benchmark (Gemma 4 12B vs. Gemini Flash)

Benchmark suite for **KanunKhata** Nepali legal RAG + document drafting on **Kaggle 2× T4 (16 GB) GPUs**.

## What It Tests
- **RAG Pipeline:** Recursive legal-structure cross-page chunking (`900/150` chars) over 8 pre-extracted Nepali/English legal documents (`data/extracted_texts/`) + **Qdrant HNSW (`m=16, ef_construct=100`)** + Hybrid Dense/Lexical reranking + context budget guard (`MAX_CONTEXT_CHARS=5500`).
- **4 Production KanunKhata Use Cases:**
  1. `nkp_precedent_verdict`: Supreme Court precedent (`निर्णय नं. ८६१०`) reasoning & order extraction.
  2. `act_amendments_timeline`: Nepali Act (`पानी जहाज दर्ता ऐन, २०२७`) amendment timeline.
  3. `judges_leave_and_benefits`: Judges Act leave & benefits lookup.
  4. `rag_grounded_drafting`: RAG-grounded Nepali legal `निवेदन` drafting with `{{placeholderName}}` rules.
- **Metrics Logged (`benchmark_results.csv` & `benchmark_report.md`):**
  - Retrieval: `Hit@K`, `MRR`, `retrieval_ms`, `context_chars`
  - Generation: `input_tokens`, `thinking_tokens`, `answer_tokens`, `tokens/sec`, `gen_ms`, `peak_vram_gib` (per GPU)
  - LLM-as-a-Judge (`1–5`): `context_relevance`, `faithfulness`, `answer_relevance`, `nepali_legal_quality`

---

## How to Run on Kaggle (2× T4 GPUs)

1. Create a new Kaggle Notebook.
2. Under **Settings → Accelerator**, select **GPU T4 x2** and enable **Internet**.
3. Under **Add-ons → Secrets**, add:
   - `HF_TOKEN` (Hugging Face token with access to Gemma 4)
   - `GEMINI_API_KEY` (Google AI Studio key for Gemini Flash + LLM-as-a-Judge)
   - `GITHUB_TOKEN` *(optional)* — Personal Access Token (`repo` scope) so `benchmark_results.csv` and `benchmark_report.md` are automatically committed and pushed to GitHub when the run finishes.
4. In the first notebook cell, run:

```python
!git clone https://github.com/BlazeWild/LOCAL_LLM_RAG_TEST.git
%cd LOCAL_LLM_RAG_TEST
!python kaggle_benchmark.py
```

5. Inspect the generated outputs in `/kaggle/working/LOCAL_LLM_RAG_TEST/`:
   - `benchmark_results.csv`
   - `benchmark_report.md`

## Environment Variables (Optional Overrides)
See [.env.example](.env.example). Example to test a different Gemma checkpoint or embedding model:

```bash
GEMMA_MODEL_ID=google/gemma-4-12b-it EMBEDDING_MODEL=BAAI/bge-m3 python kaggle_benchmark.py
```
