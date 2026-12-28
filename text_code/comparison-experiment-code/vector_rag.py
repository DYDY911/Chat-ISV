# -*- coding: utf-8 -*-
r"""
B1 vector-RAG baseline: same 382-paper corpus and generation prompt,
without the strict-refusal policy.

Usage:
  python vector_rag.py --limit 3 --out result_3.jsonl
"""
import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
INDEX_DIR = Path(
    os.environ.get("FAISS_DIR", str(REPO_ROOT / "test_data" / "env_faiss_index"))
)
QUESTIONS_FILE = Path(
    os.environ.get(
        "QUESTIONS_FILE", str(REPO_ROOT / "test_data" / "evaluation_results_LLM.csv")
    )
)

TOP_K = 16
KEEP = 8

QA_TEMPLATE = """You are an authoritative environmental engineering and materials science expert.
    Please synthesize a highly professional, fluent English answer strictly based on the provided [Context] retrieved from the domain knowledge graph.

    [CRITICAL RULES - READ CAREFULLY]:
    1. EXTREME GREEDY EXTRACTION: You MUST extract EVERYTHING relevant from the raw graph outputs. Do not ignore ANY specific chemical names, emission factors, or specific concentrations.
    2. STRICT UNIT PRESERVATION: Format numerical data logically (e.g., "11.14 g/t").
    3. ADAPTIVE SCOPE FOCUS (CRITICAL): Analyze the user's question.
       - IF the question specifies an industry/process (e.g., "steel", "sintering"), strictly filter the context and exclude irrelevant industries.
       - IF the question is GENERAL (e.g., "What are VOCs?", "Sources of Methane"), EMBRACE THE DIVERSITY of the context. Categorize your answer by the different industries or applications found in the data (e.g., "In the steel industry...", "In waste management..."). Do not artificially restrict the answer to steel if the prompt is broad.
    4. EXHAUSTIVE ENUMERATION & HIERARCHY: When asked for species or components, EXHAUSTIVELY list ALL valid entities retrieved. Group them logically by chemical family or industry source.
    5. ENTITY TYPE ISOLATION: If asked for 'ControlTech' or technologies, ONLY output equipment/methods (e.g., RTO). DO NOT output chemical species as technologies, and vice versa.
    6. ESCAPE HATCH STRICTLY LIMITED: You are ONLY allowed to output exactly "Not found" if the Context is ABSOLUTELY EMPTY (e.g., []).
    7. IGNORE METADATA: The context may contain database properties like 'source_doc', 'confidence', 'id', or similar technical labels. You MUST completely ignore these in your final output. ONLY synthesize and present the scientific and factual domain knowledge.

    8. STRICT CONTEXT MERGING (MULTI-TURN): If the Question contains "--- PREVIOUS CONTEXT ---", you MUST treat the chemical species and data listed there as ABSOLUTE FACTS. You are STRICTLY FORBIDDEN from stating "Specific VOCs were not provided" or "Not specified" if they exist in the PREVIOUS CONTEXT.
    9. ASYMMETRIC MAPPING HANDLING (CRITICAL): When mapping emission sources to control technologies across different processes (e.g., Sintering vs. Coking): IF you have VOC data for a process from the PREVIOUS CONTEXT, but NO ControlTech is found in the current context, you MUST STILL LIST ALL the specific VOCs! Simply state for the technology part: "Control Technology: Not specified in current graph retrieval." DO NOT erase or ignore the VOCs just because the technology is missing.
    10. PRESERVE PROCESS SEPARATION: You must maintain distinct categories for distinct processes (e.g., keep "Sintering" and "Coking" strictly separate) and explicitly list the exact chemical names (e.g., Chloroethane, Benzene, Formaldehyde) under each, mapping them to their specific technologies if available.
    11. EXPLICIT TECH-TO-VOC MAPPING (CRITICAL): When listing a 'Control Technology', you MUST append a brief explanation specifying EXACTLY which VOC species or chemical families (from your listed Key Characteristic VOCs) this technology is designed to mitigate.
    Example Format: "- [Technology Name] - effective for mitigating [Specific VOCs, e.g., halohydrocarbons, BTX]."
    DO NOT just list the technology without explaining its target pollutants.
    Context: {context}
    Question: {question}

    Professional Answer:"""


def load_questions(n):
    if QUESTIONS_FILE.suffix.lower() == ".csv":
        d = pd.read_csv(QUESTIONS_FILE, encoding="utf-8-sig")
    else:
        d = pd.read_excel(QUESTIONS_FILE, sheet_name="Sheet1")
    qs = [str(x).strip() for x in d["Test Question"].tolist() if str(x).strip()]
    return qs[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "vector_rag_test.jsonl"))
    a = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running the baseline.")

    from langchain_community.embeddings import HuggingFaceBgeEmbeddings
    from langchain_community.vectorstores import FAISS
    from openai import OpenAI

    emb = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=1)

    qs = load_questions(a.limit)
    print("Number of questions:", len(qs), flush=True)

    out = open(a.out, "w", encoding="utf-8")
    for i, q in enumerate(qs, 1):
        t0 = time.time()
        docs = vs.similarity_search(q, k=TOP_K)
        seen, keep = set(), []
        for d in docs:
            h = hashlib.md5(d.page_content.encode("utf-8", "ignore")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            keep.append(d)
            if len(keep) >= KEEP:
                break
        context = "\n\n".join(
            "[Passage %d | %s]\n%s" % (j, d.metadata.get("doc_id", "?"), d.page_content)
            for j, d in enumerate(keep, 1))

        prompt = QA_TEMPLATE.replace("{context}", context).replace("{question}", q)
        try:
            r = client.chat.completions.create(
                model="gpt-4o-mini", temperature=0,
                messages=[{"role": "user", "content": prompt}])
            answer = r.choices[0].message.content.strip()
            tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception as e:
            answer, tin, tout = "ERROR: %s" % e, 0, 0

        dt = time.time() - t0
        rec = {"qid": i, "question": q, "answer": answer,
               "n_passages": len(keep), "latency_s": round(dt, 2),
               "tokens_in": tin, "tokens_out": tout,
               "sources": [d.metadata.get("doc_id") for d in keep]}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print("[%d/%d] %.1fs  in=%d out=%d  pass=%d  %s" %
              (i, len(qs), dt, tin, tout, len(keep), answer[:70].replace("\n", " ")), flush=True)
    out.close()
    print("Results written to:", a.out)


if __name__ == "__main__":
    main()
