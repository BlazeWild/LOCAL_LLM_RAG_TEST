"""
KanunKhata Production RAG + Generation Benchmark (Kaggle 2x T4 16GB GPU Ready)
Compares local Gemma 4 (12B / 4-bit) vs. Gemini Flash on real Nepali legal RAG + drafting tasks.
"""

import csv
import gc
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def ensure_packages():
    run_gemma = os.getenv("RUN_LOCAL_GEMMA", "").strip().lower()
    check_gpu_pkgs = run_gemma in ("1", "true", "yes", "on") or (run_gemma == "" and _has_cuda())
    required = [
        ("qdrant_client", "qdrant-client>=1.12.0"),
        ("sentence_transformers", "sentence-transformers>=3.0.0"),
        ("dotenv", "python-dotenv"),
    ]
    if check_gpu_pkgs:
        required.extend([
            ("transformers", "transformers>=5.10.1"),
            ("accelerate", "accelerate"),
            ("bitsandbytes", "bitsandbytes"),
        ])
    missing = []
    for mod, pkg in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", *missing])


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


ensure_packages()

import torch
from dotenv import load_dotenv
from huggingface_hub import login
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, HnswConfigDiff, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
DATA_DIR = os.path.join(BASE_DIR, "data", "extracted_texts")


def get_secret(name: str, default: str = "") -> str:
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret(name)
        if val:
            return val.strip()
    except Exception:
        pass
    return (os.getenv(name) or default).strip()


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def status(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== CONFIGURATION ====================
HF_TOKEN = get_secret("HF_TOKEN")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")

# GEMMA_MODEL_ID = os.getenv("GEMMA_MODEL_ID", "google/gemma-4-12b-it").strip()
GEMMA_MODEL_ID = os.getenv("GEMMA_MODEL_ID", "google/gemma-4-31b-it").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite").strip()
DEFAULT_EMBED = "BAAI/bge-m3" if torch.cuda.is_available() else "intfloat/multilingual-e5-small"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBED).strip()

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "8192"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.1"))
ENABLE_THINKING = env_bool("ENABLE_THINKING", True)
LOAD_IN_4BIT = env_bool("LOAD_IN_4BIT", True)
RUN_LOCAL_GEMMA = env_bool("RUN_LOCAL_GEMMA", torch.cuda.is_available())
RUN_GEMINI = env_bool("RUN_GEMINI", False)
RUN_JUDGE = env_bool("RUN_JUDGE", False)
OUTPUT_SUFFIX = os.getenv("OUTPUT_SUFFIX", "_31b" if "31b" in GEMMA_MODEL_ID.lower() else "").strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "6"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "5500"))

# ==================== KANUNKHATA PRODUCTION TEST CASES ====================
RAG_SYSTEM_PROMPT = """तपाईं नेपालको अदालती कामकाजमा दक्ष 'कानुनखाता (KanunKhata)' कानुनी अनुसन्धान तथा मस्यौदा सहायक हुनुहुन्छ।

नियमहरू:
1. तल दिइएको "सन्दर्भ सामग्री (Retrieved Context)" को आधारमा मात्र उत्तर वा मस्यौदा तयार गर्नुहोस्। सन्दर्भमा नभएको मिति, दफा, रकम वा फैसला अनुमान नगर्नुहोस्।
2. प्रत्येक मुख्य तथ्यको पछाडि सन्दर्भको शीर्षकमा दिइएको वास्तविक फाइलको नाम र पृष्ठ नम्बर `[फाइलको_नाम.pdf p.X-Y]` ढाँचामा अनिवार्य उल्लेख गर्नुहोस् ("source" शब्द नलेख्नुहोस्)।
3. सन्दर्भ नेपाली वा अंग्रेजी जुनसुकै भाषामा भए पनि, प्रयोगकर्ताको प्रश्नको भाषामा स्पष्ट, शुद्ध र पूर्ण कानुनी उत्तर दिनुहोस्।
4. यदि मस्यौदा (निवेदन/प्रत्युत्तर/सूचना) तयार गर्न भनिएको छ र आवश्यक तथ्य (नाम, ठेगाना, मुद्दा नम्बर आदि) सन्दर्भमा छैनन् भने `{{placeholderName}}` ढाँचा प्रयोग गर्नुहोस्।"""

TEST_CASES = [
    {
        "id": "nkp_precedent_verdict",
        "title": "Supreme Court Precedent Verdict (Decision No. 8610)",
        "type": "rag_qa",
        "query": "सर्वोच्च अदालतले परमादेश रिट (निर्णय नं. ८६१०) मा के आदेश दियो, कुन मितिको निर्णय बदर गरियो, र मुद्दाको मुख्य विषयवस्तु के थियो?",
        "expected_file": "1785743885101-924685763-nkp-200-200-part196.pdf",
    },
    {
        "id": "act_amendments_timeline",
        "title": "Act Amendments Timeline (Water Ship Registration Act, 2027)",
        "type": "rag_qa",
        "query": "पानी जहाज दर्ता ऐन, २०२७ कहिले लालमोहर र प्रकाशन भयो, र यसमा हालसम्म कुन कुन ऐनद्वारा कहिले कहिले संशोधन गरियो?",
        "expected_file": "1786621670672-933234566-file.pdf",
    },
    {
        "id": "judges_leave_and_benefits",
        "title": "Judges Leave & Benefits",
        "type": "rag_qa",
        "query": "उच्च अदालत तथा जिल्ला अदालतका न्यायाधीशहरूको प्रसूति स्याहार बिदा र पारिश्रमिक/बिदा सम्बन्धी कानुनी व्यवस्था के छ?",
        "expected_file": "1786621980359-434549014-......pdf",
    },
    {
        "id": "rag_grounded_drafting",
        "title": "RAG-Grounded Legal Drafting (Application)",
        "type": "rag_draft",
        "query": (
            "सन्दर्भमा रहेको सर्वोच्च अदालतको परमादेश नजीर (निर्णय नं. ८६१०, परिपत्रको आधारमा मात्र कर/रोक लगाउन नहुने सिद्धान्त) "
            "उद्धृत गर्दै यातायात व्यवस्था कार्यालयमा सवारी दर्ता रोकिएको विषयमा {{applicantName}} को तर्फबाट "
            "संक्षिप्त कानुनी निवेदनको मस्यौदा तयार गर्नुहोस्। शीर्षक (# निवेदन), तथ्य, कानुनी आधार/नजीर, र मागदाबी (## खण्डहरू) राख्नुहोस्। "
            "उपलब्ध नभएको व्यक्तिगत विवरणमा {{placeholderName}} राख्नुहोस्।"
        ),
        "expected_file": "1785743885101-924685763-nkp-200-200-part196.pdf",
    },
]


# ==================== RAG: CHUNKING + QDRANT HNSW ====================
def load_extracted_docs():
    docs = []
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Missing extracted texts directory: {DATA_DIR}")
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(DATA_DIR, fname), "r", encoding="utf-8") as f:
            raw = f.read()
        pages = []
        parts = re.split(r"=== PAGE (\d+) \(fallback=(?:True|False)\) ===\n", raw)
        for i in range(1, len(parts), 2):
            pnum = int(parts[i])
            ptext = parts[i + 1].strip()
            if ptext:
                pages.append({"page": pnum, "text": ptext})
        docs.append({"source": fname[:-4], "pages": pages})
    return docs


def recursive_legal_chunk(docs, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    heading_re = re.compile(r"(?=\n(?:दफा|धारा|प्रकरण|परिच्छेद|Section|Article|\d+\.)\s)")
    chunks = []
    for doc in docs:
        units = []
        for p in doc["pages"]:
            for sec in heading_re.split(p["text"]):
                for line in sec.split("\n"):
                    line = line.strip()
                    if line:
                        units.append((line, p["page"]))
        cur_units, cur_len = [], 0
        for seg, pnum in units:
            if len(seg) > chunk_size:
                for w in seg.split():
                    if cur_len + len(w) + 1 > chunk_size and cur_units:
                        chunks.append({
                            "text": " ".join(u[0] for u in cur_units),
                            "page": cur_units[0][1],
                            "page_end": cur_units[-1][1],
                            "source": doc["source"],
                        })
                        ov, ov_len = [], 0
                        for prev in reversed(cur_units):
                            if ov_len + len(prev[0]) + 1 <= overlap:
                                ov.insert(0, prev)
                                ov_len += len(prev[0]) + 1
                            else:
                                break
                        cur_units, cur_len = ov, ov_len
                    cur_units.append((w, pnum))
                    cur_len += len(w) + 1
                continue

            if cur_len + len(seg) + 1 > chunk_size and cur_units:
                chunks.append({
                    "text": "\n".join(u[0] for u in cur_units),
                    "page": cur_units[0][1],
                    "page_end": cur_units[-1][1],
                    "source": doc["source"],
                })
                ov, ov_len = [], 0
                for prev in reversed(cur_units):
                    if ov_len + len(prev[0]) + 1 <= overlap:
                        ov.insert(0, prev)
                        ov_len += len(prev[0]) + 1
                    else:
                        break
                cur_units, cur_len = ov, ov_len
            cur_units.append((seg, pnum))
            cur_len += len(seg) + 1

        if cur_units:
            chunks.append({
                "text": "\n".join(u[0] for u in cur_units),
                "page": cur_units[0][1],
                "page_end": cur_units[-1][1],
                "source": doc["source"],
            })
    return chunks


def lexical_score(query: str, text: str) -> float:
    terms = [t.lower() for t in re.split(r"[\s,।?()]+", query) if len(t) > 1]
    if not terms:
        return 0.0
    t_low = text.lower()
    return sum(1 for t in terms if t in t_low) / len(terms)


def build_qdrant_index():
    docs = load_extracted_docs()
    chunks = recursive_legal_chunk(docs)
    status(f"Loaded {len(docs)} docs -> {len(chunks)} recursive cross-page chunks.")

    use_e5 = "e5" in EMBEDDING_MODEL.lower()
    status(f"Loading embedding model: {EMBEDDING_MODEL}")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    passages = [f"passage: {c['text']}" if use_e5 else c["text"] for c in chunks]

    t0 = time.perf_counter()
    vectors = embed_model.encode(passages, normalize_embeddings=True, batch_size=32, show_progress_bar=False).tolist()
    embed_s = time.perf_counter() - t0
    status(f"Embedded {len(chunks)} chunks ({len(vectors[0])}-dim) in {embed_s:.2f}s")

    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        collection_name="kanunkhata_eval",
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )
    qdrant.upsert(
        collection_name="kanunkhata_eval",
        points=[
            PointStruct(
                id=i,
                vector=vectors[i],
                payload={
                    "text": chunks[i]["text"],
                    "source": chunks[i]["source"],
                    "page": chunks[i]["page"],
                    "page_end": chunks[i]["page_end"],
                },
            )
            for i in range(len(chunks))
        ],
    )
    return embed_model, qdrant, use_e5, len(chunks), embed_s


def retrieve_context(query: str, expected_file: str, embed_model, qdrant, use_e5: bool):
    q_in = f"query: {query}" if use_e5 else query
    t0 = time.perf_counter()
    q_vec = embed_model.encode([q_in], normalize_embeddings=True).tolist()[0]
    candidates = qdrant.query_points(collection_name="kanunkhata_eval", query=q_vec, limit=TOP_K * 3).points
    reranked = sorted(
        candidates,
        key=lambda p: 0.7 * p.score + 0.3 * lexical_score(query, p.payload["text"]),
        reverse=True,
    )
    selected, used_chars = [], 0
    for p in reranked:
        if len(selected) >= TOP_K or used_chars + len(p.payload["text"]) > MAX_CONTEXT_CHARS:
            break
        selected.append(p)
        used_chars += len(p.payload["text"])
    retrieval_ms = (time.perf_counter() - t0) * 1000

    rank = next((i + 1 for i, p in enumerate(selected) if p.payload["source"] == expected_file), None)
    ctx_str = "\n\n---\n\n".join(
        f"[{p.payload['source']} p.{p.payload['page']}-{p.payload['page_end']}]\n{p.payload['text']}"
        for p in selected
    )
    return ctx_str, selected, used_chars, rank, retrieval_ms


# ==================== MODEL RUNNERS ====================
def split_thinking(text: str):
    patterns = [
        r"<\|channel\|>thought\s*([\s\S]*?)<\|channel\|>",
        r"<\|channel>thought\s*([\s\S]*?)<channel\|>",
        r"<(?:thought|think)>([\s\S]*?)</(?:thought|think)>",
        r"<unused94>thought\s*([\s\S]*?)<unused95>",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            thinking = m.group(1).strip()
            visible = re.sub(pat, "", text, count=1).strip()
            return thinking, visible

    # Fallback if generation was truncated before the closing thinking tag
    unclosed_patterns = [
        r"<\|channel\|>thought\s*([\s\S]*)$",
        r"<\|channel>thought\s*([\s\S]*)$",
        r"<(?:thought|think)>([\s\S]*)$",
        r"<unused94>thought\s*([\s\S]*)$",
    ]
    for pat in unclosed_patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).strip(), ""

    return "", text.strip()


def get_peak_vram_gib():
    if not torch.cuda.is_available():
        return 0.0, {}
    per_gpu = {}
    total = 0.0
    for idx in range(torch.cuda.device_count()):
        peak = torch.cuda.max_memory_allocated(idx) / (1024**3)
        per_gpu[f"gpu_{idx}"] = round(peak, 2)
        total += peak
    return round(total, 2), per_gpu


def run_gemma_suite(prepared_cases):
    if not torch.cuda.is_available():
        status("No CUDA GPU detected; skipping local Gemma 4 run.")
        return []

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    status(f"Loading local Gemma 4: {GEMMA_MODEL_ID} (4-bit={LOAD_IN_4BIT}, GPUs={torch.cuda.device_count()})")
    t0 = time.perf_counter()

    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if LOAD_IN_4BIT
        else None
    )

    is_multimodal = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            GEMMA_MODEL_ID,
            device_map="auto",
            quantization_config=quant_cfg,
            torch_dtype=torch.float16,
        )
    except Exception:
        is_multimodal = True
        tokenizer = AutoProcessor.from_pretrained(GEMMA_MODEL_ID)
        model = AutoModelForImageTextToText.from_pretrained(
            GEMMA_MODEL_ID,
            device_map="auto",
            quantization_config=quant_cfg,
            torch_dtype=torch.float16,
        )

    load_s = time.perf_counter() - t0
    status(f"Loaded {GEMMA_MODEL_ID} in {load_s:.1f}s (multimodal_loader={is_multimodal})")

    outputs = []
    for case in prepared_cases:
        for idx in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(idx)

        messages = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": f"सन्दर्भ सामग्री:\n{case['ctx_str']}\n\nप्रश्न/निर्देशन:\n{case['query']}"},
        ]

        tok_obj = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=ENABLE_THINKING
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tok_obj(prompt_text, return_tensors="pt").to(model.device)
        input_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs = {
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": TEMPERATURE > 0,
            "repetition_penalty": REPETITION_PENALTY,
        }
        if TEMPERATURE > 0:
            gen_kwargs["temperature"] = TEMPERATURE
            gen_kwargs["top_p"] = TOP_P

        t_gen = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(**inputs, **gen_kwargs)
        gen_ms = (time.perf_counter() - t_gen) * 1000

        new_ids = gen_ids[0][input_tokens:]
        total_out_tokens = int(new_ids.shape[0])
        raw_with_special = tok_obj.decode(new_ids, skip_special_tokens=False)
        thinking_text, visible_raw = split_thinking(raw_with_special)
        visible_text = re.sub(r"<\|[^>]+\|>|<turn\|>|<eos>|<bos>|<pad>|<end_of_turn>", "", visible_raw).strip()
        if not visible_text and thinking_text:
            visible_text = "[ERROR: Truncated inside thinking block before final answer]"
        think_tokens = len(tok_obj.encode(thinking_text, add_special_tokens=False)) if thinking_text else 0
        answer_tokens = max(total_out_tokens - think_tokens, 0)
        tok_per_s = round(total_out_tokens / max(gen_ms / 1000.0, 1e-6), 2)
        peak_total_gib, peak_per_gpu = get_peak_vram_gib()

        outputs.append({
            "case_id": case["id"],
            "model": GEMMA_MODEL_ID,
            "input_tokens": input_tokens,
            "thinking_tokens": think_tokens,
            "answer_tokens": answer_tokens,
            "total_out_tokens": total_out_tokens,
            "tok_per_sec": tok_per_s,
            "gen_ms": round(gen_ms, 1),
            "peak_vram_gib": peak_total_gib,
            "peak_per_gpu": json.dumps(peak_per_gpu),
            "thinking": thinking_text,
            "answer": visible_text,
        })
        status(
            f"[Gemma] {case['id']}: in={input_tokens} | out={total_out_tokens} (think={think_tokens}) | "
            f"{tok_per_s} tok/s | {gen_ms:.0f}ms | peak_vram={peak_total_gib} GiB"
        )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def call_gemini_rest(system_prompt: str, user_prompt: str, model_name: str, max_tokens: int, json_mode: bool = False):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
    gen_cfg = {"maxOutputTokens": max_tokens, "temperature": TEMPERATURE}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    payload = json.dumps({
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")

    last_err = None
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000
            parts = data["candidates"][0]["content"]["parts"]
            text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
            usage = data.get("usageMetadata", {})
            return text, elapsed_ms, usage
        except Exception as e:
            last_err = e
            time.sleep(2 ** (attempt + 1))
    raise last_err


def run_gemini_suite(prepared_cases):
    if not GEMINI_API_KEY:
        status("GEMINI_API_KEY not set; skipping Gemini comparison.")
        return []

    outputs = []
    for case in prepared_cases:
        user_msg = f"सन्दर्भ सामग्री:\n{case['ctx_str']}\n\nप्रश्न/निर्देशन:\n{case['query']}"
        try:
            text, gen_ms, usage = call_gemini_rest(RAG_SYSTEM_PROMPT, user_msg, GEMINI_MODEL, MAX_NEW_TOKENS)
            in_tok = int(usage.get("promptTokenCount", 0))
            out_tok = int(usage.get("candidatesTokenCount", 0))
            think_tok = int(usage.get("thoughtsTokenCount", 0))
            tok_per_s = round(out_tok / max(gen_ms / 1000.0, 1e-6), 2) if out_tok else 0.0
        except Exception as e:
            text, gen_ms, in_tok, out_tok, think_tok, tok_per_s = f"[ERROR: {e}]", 0.0, 0, 0, 0, 0.0

        outputs.append({
            "case_id": case["id"],
            "model": GEMINI_MODEL,
            "input_tokens": in_tok,
            "thinking_tokens": think_tok,
            "answer_tokens": max(out_tok - think_tok, 0),
            "total_out_tokens": out_tok,
            "tok_per_sec": tok_per_s,
            "gen_ms": round(gen_ms, 1),
            "peak_vram_gib": 0.0,
            "peak_per_gpu": "{}",
            "answer": text,
        })
        status(f"[Gemini] {case['id']}: in={in_tok} | out={out_tok} | {tok_per_s} tok/s | {gen_ms:.0f}ms")
    return outputs


# ==================== LLM-AS-A-JUDGE EVALUATION ====================
JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator for KanunKhata (Nepali Legal AI). Score the output from 1 to 5 (integer) on 4 criteria:\n"
    "1) context_relevance: Are the retrieved context chunks relevant to the query?\n"
    "2) faithfulness: Are all facts/dates/laws grounded strictly in the retrieved context (no hallucination)?\n"
    "3) answer_relevance: Does the answer/draft completely fulfill the query?\n"
    "4) nepali_legal_quality: Is the Nepali Devanagari grammar, legal terminology, length, and formatting/placeholders clean?\n"
    'Return ONLY JSON: {"context_relevance": int, "faithfulness": int, "answer_relevance": int, "nepali_legal_quality": int, "reason": "1 concise sentence"}'
)


def judge_outputs(prepared_cases, model_outputs):
    case_map = {c["id"]: c for c in prepared_cases}
    evaluated = []
    for row in model_outputs:
        case = case_map[row["case_id"]]
        if RUN_JUDGE and GEMINI_API_KEY and not row["answer"].startswith("[ERROR:"):
            prompt = (
                f"Query: {case['query']}\n\nRetrieved Context:\n{case['ctx_str']}\n\n"
                f"Model ({row['model']}) Answer:\n{row['answer']}"
            )
            try:
                raw, _, _ = call_gemini_rest(JUDGE_SYSTEM_PROMPT, prompt, JUDGE_MODEL, 400, json_mode=True)
                j = json.loads(raw)
            except Exception as e:
                j = {
                    "context_relevance": 0,
                    "faithfulness": 0,
                    "answer_relevance": 0,
                    "nepali_legal_quality": 0,
                    "reason": f"Judge error: {e}",
                }
        else:
            j = {
                "context_relevance": 0,
                "faithfulness": 0,
                "answer_relevance": 0,
                "nepali_legal_quality": 0,
                "reason": "GEMINI_API_KEY not set for LLM-as-a-Judge",
            }
        evaluated.append({**row, **case["retrieval_meta"], **j})
    return evaluated


def save_reports(rows):
    csv_name = f"benchmark_results{OUTPUT_SUFFIX}.csv"
    csv_path = os.path.join(BASE_DIR, csv_name)
    fields = [
        "case_id", "model", "retrieval_rank", "retrieval_ms", "context_chars",
        "input_tokens", "thinking_tokens", "answer_tokens", "total_out_tokens",
        "tok_per_sec", "gen_ms", "peak_vram_gib", "peak_per_gpu",
        "context_relevance", "faithfulness", "answer_relevance", "nepali_legal_quality", "reason",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    case_info = {c["id"]: c for c in TEST_CASES}
    md_name = f"benchmark_report{OUTPUT_SUFFIX}.md"
    md_path = os.path.join(BASE_DIR, md_name)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# KanunKhata Benchmark Report: Gemma 4 vs. Gemini Flash\n\n")
        f.write(f"- **Embedding:** `{EMBEDDING_MODEL}` | **Chunking:** `{CHUNK_SIZE}/{CHUNK_OVERLAP}` cross-page | **Qdrant HNSW:** `m=16, ef_construct=100`\n")
        f.write(f"- **Gemma Model:** `{GEMMA_MODEL_ID}` (4-bit={LOAD_IN_4BIT}, thinking={ENABLE_THINKING}) | **Gemini Model:** `{GEMINI_MODEL}`\n\n")
        f.write("| Case | Model | Rank | Retr (ms) | In Tok | Out Tok (Think) | Tok/s | Gen (ms) | Peak VRAM (GiB) | Ctx | Faith | Ans | Nepali |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in rows:
            title = case_info.get(r["case_id"], {}).get("title", r["case_id"])
            f.write(
                f"| {title} | `{r['model']}` | {r['retrieval_rank']} | {r['retrieval_ms']} | "
                f"{r['input_tokens']} | {r['total_out_tokens']} ({r['thinking_tokens']}) | {r['tok_per_sec']} | "
                f"{r['gen_ms']} | {r['peak_vram_gib']} | {r['context_relevance']}/5 | {r['faithfulness']}/5 | "
                f"{r['answer_relevance']}/5 | {r['nepali_legal_quality']}/5 |\n"
            )
        f.write("\n## Generated Outputs\n")
        for r in rows:
            c = case_info.get(r["case_id"], {})
            title = c.get("title", r["case_id"])
            query = c.get("query", "")
            f.write(f"\n### {title} — `{r['model']}`\n")
            if query:
                f.write(f"**Question:** {query}\n\n")
            f.write(f"**Judge Note:** {r['reason']}\n\n")
            thinking_txt = (r.get("thinking") or "").strip()
            if thinking_txt:
                quoted = "\n".join(f"> {line}" if line else ">" for line in thinking_txt.splitlines())
                f.write(f"**Thinking:**\n\n{quoted}\n\n")
            f.write(f"**Answer:**\n\n{r['answer']}\n")

    status(f"Saved CSV -> {csv_path}")
    status(f"Saved Report -> {md_path}")


def push_results_to_github():
    gh_token = get_secret("GITHUB_TOKEN") or get_secret("GH_TOKEN")
    if not gh_token:
        status("GITHUB_TOKEN not set; skipping auto-push. Files remain saved locally.")
        return
    try:
        subprocess.run(["git", "-C", BASE_DIR, "config", "user.name", "Kaggle Benchmark"], check=True)
        subprocess.run(["git", "-C", BASE_DIR, "config", "user.email", "benchmark@users.noreply.github.com"], check=True)
        subprocess.run(["git", "-C", BASE_DIR, "add", f"benchmark_results{OUTPUT_SUFFIX}.csv", f"benchmark_report{OUTPUT_SUFFIX}.md"], check=True)
        diff = subprocess.run(["git", "-C", BASE_DIR, "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            status("No new benchmark changes to commit.")
            return
        msg = f"Add Kaggle benchmark results ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
        subprocess.run(["git", "-C", BASE_DIR, "commit", "-m", msg], check=True)
        remote_url = f"https://x-access-token:{gh_token}@github.com/BlazeWild/LOCAL_LLM_RAG_TEST.git"
        subprocess.run(["git", "-C", BASE_DIR, "push", remote_url, "HEAD:main"], check=True)
        status("Pushed benchmark_results.csv and benchmark_report.md to GitHub.")
    except Exception as e:
        status(f"GitHub auto-push warning: {e}")


def load_existing_outputs():
    import csv

    csv_candidates = [
        p for p in [
            os.path.join(BASE_DIR, f"benchmark_results{OUTPUT_SUFFIX}.csv"),
            os.path.join(BASE_DIR, "benchmark_results.csv"),
            os.path.join(BASE_DIR, "benchmark_results (1).csv"),
        ]
        if os.path.exists(p)
    ]
    csv_path = csv_candidates[0] if csv_candidates else None
    md_path = os.path.join(BASE_DIR, f"benchmark_report{OUTPUT_SUFFIX}.md")
    if not os.path.exists(md_path):
        md_path = os.path.join(BASE_DIR, "benchmark_report.md")
    if not csv_path or not os.path.exists(md_path):
        status("No existing benchmark CSV/report found to evaluate.")
        return []

    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    title_to_id = {c["title"]: c["id"] for c in TEST_CASES}
    answers = {}
    thinkings = {}
    section_pat = re.compile(
        r"^###\s+(.+?)\s+—\s+`([^`]+)`\s*\n(?:\*\*Question:\*\*[^\n]*\n\n)?\*\*Judge Note:\*\*[^\n]*\n\n([\s\S]*?)(?=\n###\s+|\Z)",
        re.MULTILINE,
    )
    for m in section_pat.finditer(md_text):
        raw_case, model_name, body = m.group(1).strip(), m.group(2), m.group(3)
        case_id = title_to_id.get(raw_case, raw_case)
        body = re.sub(r"<turn\|>|<\|[^>]+\|>", "", body).strip()
        think_txt = ""
        resp_match = re.search(r"\*\*(?:Response|Answer):\*\*\s*\n\n([\s\S]*)$", body)
        if resp_match:
            ans = resp_match.group(1).strip()
            think_match = re.search(r"\*\*Thinking:\*\*\s*\n\n([\s\S]*?)\n\n\*\*(?:Response|Answer):\*\*", body)
            if think_match:
                think_txt = re.sub(r"^>\s?", "", think_match.group(1), flags=re.MULTILINE).strip()
        else:
            ans = body
        answers[(case_id, model_name)] = ans
        if think_txt:
            thinkings[(case_id, model_name)] = think_txt

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["case_id"], r["model"])
            rows.append({
                "case_id": r["case_id"],
                "model": r["model"],
                "input_tokens": int(r["input_tokens"]),
                "thinking_tokens": int(r["thinking_tokens"]),
                "answer_tokens": int(r["answer_tokens"]),
                "total_out_tokens": int(r["total_out_tokens"]),
                "tok_per_sec": float(r["tok_per_sec"]),
                "gen_ms": float(r["gen_ms"]),
                "peak_vram_gib": float(r["peak_vram_gib"]),
                "peak_per_gpu": r["peak_per_gpu"],
                "thinking": thinkings.get(key, ""),
                "answer": answers.get(key, ""),
            })
    status(f"Loaded {len(rows)} existing outputs from {os.path.basename(csv_path)} & benchmark_report.md")
    return rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if HF_TOKEN:
        login(token=HF_TOKEN)
        status("Signed in to Hugging Face.")

    embed_model, qdrant, use_e5, _, _ = build_qdrant_index()

    prepared_cases = []
    for c in TEST_CASES:
        ctx_str, selected, used_chars, rank, retr_ms = retrieve_context(
            c["query"], c["expected_file"], embed_model, qdrant, use_e5
        )
        prepared_cases.append({
            **c,
            "ctx_str": ctx_str,
            "retrieval_meta": {
                "retrieval_rank": rank,
                "retrieval_ms": round(retr_ms, 1),
                "context_chars": used_chars,
                "selected_chunks": len(selected),
            },
        })
        status(f"[Retrieval] {c['id']}: rank={rank} | chunks={len(selected)} ({used_chars} chars) | {retr_ms:.1f}ms")

    # Free embedding model VRAM before loading Gemma 4 on T4s
    del embed_model, qdrant
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_existing = env_bool("EVAL_EXISTING", False) or ("--eval-existing" in sys.argv)
    all_outputs = []
    if eval_existing:
        all_outputs.extend(load_existing_outputs())
    elif RUN_LOCAL_GEMMA:
        all_outputs.extend(run_gemma_suite(prepared_cases))
        save_reports([{**r, **next(c["retrieval_meta"] for c in prepared_cases if c["id"] == r["case_id"]),
                       "context_relevance": 0, "faithfulness": 0, "answer_relevance": 0,
                       "nepali_legal_quality": 0, "reason": "Pending judge"} for r in all_outputs])
    if eval_existing or RUN_GEMINI:
        all_outputs.extend(run_gemini_suite(prepared_cases))

    evaluated = judge_outputs(prepared_cases, all_outputs)
    save_reports(evaluated)
    push_results_to_github()


if __name__ == "__main__":
    main()
