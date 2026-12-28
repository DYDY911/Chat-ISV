# -*- coding: utf-8 -*-
r"""Freeze current C3 and send only its Not found questions to Wikipedia.

The 89 successful C3 answers are reused byte-for-byte. No graph or vector query
is rerun. The Wikipedia calls reproduce the current Chat-ISV fallback prompts
and the current DirectWikipediaQueryRun transport.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from collections import Counter

import pandas as pd
import requests

try:
    from langchain_community.callbacks import get_openai_callback
    from langchain_openai import ChatOpenAI
except ImportError as exc:
    raise SystemExit("Install the existing langchain dependencies first.") from exc


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT_CSV = ROOT / "inputs" / "C3_evaluation_results_snapshot.csv"
OUTPUT_DIR = ROOT / "C3_Wiki"
RUN_LOG = OUTPUT_DIR / "C3_Wiki_11_run.jsonl"
RUN_RAW_LOG = OUTPUT_DIR / "C3_Wiki_11_run.log"
COMBINED_JSONL = OUTPUT_DIR / "C3_Wiki_100.jsonl"
SUMMARY_JSON = OUTPUT_DIR / "C3_Wiki_summary.json"
NEW_EXPERT_CSV = OUTPUT_DIR / "C3_Wiki_new11_expert_scores_blank.csv"
COMPLETION_EXPERT_CSV = OUTPUT_DIR / "C3_Wiki_100_expert_scores_for_completion.csv"
ANSWERS_MD = OUTPUT_DIR / "C3_Wiki_11_answers.md"

MODEL = "gpt-4o-mini"
WIKI_PREFIX = "**🌐 [Web API] Global knowledge fallback:**"
WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "Chat-ISV/1.0 (academic research)"}


def timestamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def log_line(handle, message: str) -> None:
    line = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), message)
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda item: int(item["qid"])):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def wiki_get(api: str, params: dict, timeout: float, attempts: int = 3) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                api,
                params=params,
                headers=WIKI_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Wikipedia response is not a JSON object")
            return payload
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(attempt * 2)
    raise last_error if last_error else RuntimeError("Wikipedia request failed")


def wiki_lookup(query: str, top_k: int = 2, timeout: float = 20.0) -> str:
    """Current Chat-ISV REST Wikipedia lookup, with transport retries only."""
    search = wiki_get(
        WIKI_API_URL,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": top_k,
        },
        timeout,
    )
    texts: list[str] = []
    for hit in search.get("query", {}).get("search", []):
        title = hit.get("title", "")
        if not title:
            continue
        page = wiki_get(
            WIKI_API_URL,
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exintro": 1,
                "redirects": 1,
                "titles": title,
                "format": "json",
            },
            timeout,
        )
        for page_data in page.get("query", {}).get("pages", {}).values():
            extract = page_data.get("extract", "")
            if extract:
                texts.append("[%s] %s" % (title, extract[:800]))
    return "\n\n".join(texts)


def classify_route(answer: str, error: str) -> str:
    if error or answer.startswith("System Error:"):
        return "Error"
    if (
        "no relevant information was found across all three retrieval tiers"
        in answer
        or "No good Wikipedia Results found" in answer
    ):
        return "Not found"
    return "Wikipedia"


def strip_wiki_prefix(answer: str) -> str:
    text = str(answer or "").strip()
    if text.startswith(WIKI_PREFIX):
        return text[len(WIKI_PREFIX):].strip()
    return text


def expert_columns(frame: pd.DataFrame) -> list[str]:
    result = []
    for letter in "ABCD":
        candidate = next(
            (
                name
                for name in (f"Expert {letter}", f"Expert{letter}")
                if name in frame.columns
            ),
            None,
        )
        if candidate is None:
            raise ValueError(f"Missing expert column {letter}")
        result.append(candidate)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--qids",
        default="",
        help="Optional comma-separated C3 question IDs; default is all Not found IDs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun selected question IDs even if prior records exist.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INPUT_CSV).sort_values("ID").reset_index(drop=True)
    if len(frame) != 100 or frame["ID"].nunique() != 100:
        raise ValueError("Expected 100 current C3 records with unique IDs.")
    missing = frame[frame["Route_Layer"].astype(str).eq("Not found")].copy()
    if len(missing) != 11:
        raise ValueError(
            "Expected exactly 11 current C3 Not found questions, found %d."
            % len(missing)
        )

    missing_qids = [int(value) for value in missing["ID"]]
    pd.DataFrame(
        {
            "Question_ID": missing_qids,
            "Question": missing["Test Question"].tolist(),
            "Ground_Truth": missing["Ground Truth"].tolist(),
        }
    ).to_csv(ROOT / "inputs" / "C3_not_found_11.csv", index=False, encoding="utf-8-sig")

    completed = {
        int(record["qid"]): record
        for record in load_jsonl(RUN_LOG)
        if not record.get("error")
        and record.get("route") in {"Wikipedia", "Not found"}
    }
    requested_qids = (
        [int(value) for value in args.qids.split(",") if value.strip()]
        if args.qids.strip()
        else missing_qids
    )
    unexpected_qids = sorted(set(requested_qids) - set(missing_qids))
    if unexpected_qids:
        raise ValueError(f"Requested qids are not current C3 Not found IDs: {unexpected_qids}")
    if args.force:
        pending = requested_qids
        for qid in requested_qids:
            completed.pop(qid, None)
    else:
        pending = [qid for qid in requested_qids if qid not in completed]

    llm_kwargs = {
        "model": MODEL,
        "temperature": 0,
        "openai_api_key": api_key,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
    }
    if base_url.strip():
        llm_kwargs["base_url"] = base_url.strip()
    llm = ChatOpenAI(**llm_kwargs)

    log_handle = RUN_RAW_LOG.open("a", encoding="utf-8")
    started_at = timestamp()
    wall_start = time.time()
    log_line(log_handle, "C3+Wiki current nested fallback start")
    log_line(
        log_handle,
        "c3_source=%s sha256=%s not_found=%d completed=%d pending=%d model=%s temperature=0"
        % (INPUT_CSV, sha256(INPUT_CSV), len(missing), len(completed), len(pending), MODEL),
    )

    for index, qid in enumerate(pending, start=1):
        source = frame[frame["ID"].astype(int) == qid].iloc[0]
        question = str(source["Test Question"])
        question_started = time.perf_counter()
        keyword_ms = summary_ms = wiki_ms = 0.0
        keyword = wiki_result = ""
        wiki_lookup_error = ""
        answer = ""
        error = ""
        calls = tokens_in = tokens_out = 0
        try:
            with get_openai_callback() as callback:
                keyword_started = time.perf_counter()
                keyword = llm.invoke(
                    f"Extract a core noun from the following sentence: {question}"
                ).content.strip()
                keyword_ms = (time.perf_counter() - keyword_started) * 1000.0

                wiki_started = time.perf_counter()
                try:
                    wiki_result = wiki_lookup(keyword, top_k=2)
                except Exception as exc:
                    wiki_result = ""
                    wiki_lookup_error = str(exc)
                    print(f"Wikipedia lookup failed: {exc}")
                finally:
                    wiki_ms = (time.perf_counter() - wiki_started) * 1000.0

                if wiki_lookup_error:
                    answer = f"System Error: Wikipedia lookup failed: {wiki_lookup_error}"
                    error = wiki_lookup_error
                elif wiki_result:
                    summary_started = time.perf_counter()
                    summary = llm.invoke(
                        f"Summarize the following to answer '{question}': {wiki_result}"
                    ).content
                    summary_ms = (time.perf_counter() - summary_started) * 1000.0
                    answer = f"{WIKI_PREFIX}\n\n{summary}"
                else:
                    answer = (
                        "😔 Sorry, no relevant information was found across all "
                        "three retrieval tiers."
                    )
            calls = callback.successful_requests
            tokens_in = callback.prompt_tokens
            tokens_out = callback.completion_tokens
        except Exception as exc:
            error = str(exc)
            answer = f"System Error: {exc}"

        latency = time.perf_counter() - question_started
        route = classify_route(answer, error)
        record = {
            "qid": qid,
            "ts": timestamp(),
            "question": question,
            "ground_truth": str(source["Ground Truth"]),
            "answer": strip_wiki_prefix(answer),
            "raw_answer": answer,
            "error": error,
            "route": route,
            "tier": 3 if route in {"Wikipedia", "Not found"} else 0,
            "base_c3_route": "Not found",
            "wiki_keyword": keyword,
            "wiki_raw_chars": len(wiki_result),
            "wiki_raw_text": wiki_result,
            "wiki_lookup_error": wiki_lookup_error,
            "n_llm_calls": calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_s": round(latency, 3),
            "stage_timing_ms": {
                "wikipedia_keyword_ms": round(keyword_ms, 3),
                "wikipedia_api_ms": round(wiki_ms, 3),
                "wikipedia_summary_ms": round(summary_ms, 3),
                "question_total_ms": round(latency * 1000.0, 3),
            },
            "source_c3_sha256": sha256(INPUT_CSV),
            "wikipedia_transport": "direct_rest_current_chat_isv",
        }
        completed[qid] = record
        write_jsonl(RUN_LOG, list(completed.values()))
        log_line(
            log_handle,
            "[%2d/%2d] qid=%3d route=%-9s %6.2fs calls=%d in=%d out=%d keyword=%r"
            % (
                index,
                len(pending),
                qid,
                route,
                latency,
                calls,
                tokens_in,
                tokens_out,
                keyword[:80],
            ),
        )

    wiki_records = load_jsonl(RUN_LOG)
    normalized_records = []
    for record in wiki_records:
        value = str(record.get("answer", ""))
        if value.startswith(WIKI_PREFIX):
            record["raw_answer"] = record.get("raw_answer", value)
            record["answer"] = strip_wiki_prefix(value)
        normalized_records.append(record)
    write_jsonl(RUN_LOG, normalized_records)
    wiki_records = normalized_records
    wiki_by_qid = {int(record["qid"]): record for record in wiki_records}
    if set(wiki_by_qid) != set(missing_qids):
        raise RuntimeError("Wikipedia run is incomplete.")

    combined_records = []
    combined_eval_rows = []
    exp_cols = expert_columns(frame)
    for _, row in frame.iterrows():
        qid = int(row["ID"])
        base_route = str(row["Route_Layer"])
        if qid in wiki_by_qid:
            wiki = wiki_by_qid[qid]
            answer = wiki["answer"]
            route = wiki["route"]
            runtime = float(row["Runtime_sec"]) + float(wiki["latency_s"])
            calls = int(row["LLM_Calls"]) + int(wiki["n_llm_calls"])
            tokens_in = int(row["Tokens_In"]) + int(wiki["tokens_in"])
            tokens_out = int(row["Tokens_Out"]) + int(wiki["tokens_out"])
            inherited = False
        else:
            wiki = {}
            answer = str(row["Answer"])
            route = base_route
            runtime = float(row["Runtime_sec"])
            calls = int(row["LLM_Calls"])
            tokens_in = int(row["Tokens_In"])
            tokens_out = int(row["Tokens_Out"])
            inherited = True
        record = {
            "qid": qid,
            "question": str(row["Test Question"]),
            "ground_truth": str(row["Ground Truth"]),
            "answer": answer,
            "route": route,
            "inherited_from_c3": inherited,
            "base_c3_route": base_route,
            "runtime_s": runtime,
            "n_llm_calls": calls,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "error": wiki.get("error", ""),
            "wiki_keyword": wiki.get("wiki_keyword", ""),
            "wiki_raw_chars": wiki.get("wiki_raw_chars", 0),
        }
        combined_records.append(record)
        combined_eval_rows.append(
            {
                "ID": qid,
                "Test Question": str(row["Test Question"]),
                "Answer": answer,
                "Ground Truth": str(row["Ground Truth"]),
                "Expert A": row[exp_cols[0]] if inherited else "",
                "Expert B": row[exp_cols[1]] if inherited else "",
                "Expert C": row[exp_cols[2]] if inherited else "",
                "Expert D": row[exp_cols[3]] if inherited else "",
                "Route_Layer": route,
                "Runtime_sec": runtime,
                "LLM_Calls": calls,
                "Tokens_In": tokens_in,
                "Tokens_Out": tokens_out,
                "Notes": "",
            }
        )
    write_jsonl(COMBINED_JSONL, combined_records)
    pd.DataFrame(combined_eval_rows).to_csv(
        COMPLETION_EXPERT_CSV, index=False, encoding="utf-8-sig"
    )

    new_rows = []
    for qid in missing_qids:
        record = wiki_by_qid[qid]
        source = frame[frame["ID"].astype(int) == qid].iloc[0]
        new_rows.append(
            {
                "ID": qid,
                "Test Question": str(source["Test Question"]),
                "Answer": record["answer"],
                "Ground Truth": str(source["Ground Truth"]),
                "Expert A": "",
                "Expert B": "",
                "Expert C": "",
                "Expert D": "",
                "Notes": "",
            }
        )
    pd.DataFrame(new_rows).to_csv(NEW_EXPERT_CSV, index=False, encoding="utf-8-sig")

    answer_lines = ["# C3+Wiki answers for the 11 newly routed questions", ""]
    for row in new_rows:
        answer_lines.extend(
            [
                f"## Q{row['ID']}",
                "",
                f"**Question:** {row['Test Question']}",
                "",
                f"**Route:** {wiki_by_qid[row['ID']]['route']}",
                "",
                row["Answer"],
                "",
            ]
        )
    ANSWERS_MD.write_text("\n".join(answer_lines), encoding="utf-8")

    route_counts = Counter(record["route"] for record in combined_records)
    summary = {
        "experiment": "C3_current_frozen_plus_nested_Wikipedia",
        "started_at": started_at,
        "finished_at": timestamp(),
        "source_c3_csv": str(INPUT_CSV),
        "source_c3_sha256": sha256(INPUT_CSV),
        "n": len(combined_records),
        "c3_reused_answers": len(combined_records) - len(missing_qids),
        "new_wikipedia_answers": len(missing_qids),
        "route_counts": dict(sorted(route_counts.items())),
        "missing_qids": missing_qids,
        "model": MODEL,
        "temperature": 0,
        "wikipedia_top_k": 2,
        "wikipedia_summary_chars_per_page": 800,
        "llm_timeout_s": args.timeout,
        "llm_max_retries": args.max_retries,
        "c3_total_calls": int(frame["LLM_Calls"].sum()),
        "c3_total_tokens": int(
            frame["Tokens_In"].sum() + frame["Tokens_Out"].sum()
        ),
        "wiki_new_calls": int(sum(int(r["n_llm_calls"]) for r in wiki_records)),
        "wiki_new_tokens_in": int(sum(int(r["tokens_in"]) for r in wiki_records)),
        "wiki_new_tokens_out": int(sum(int(r["tokens_out"]) for r in wiki_records)),
        "combined_total_calls": int(sum(r["n_llm_calls"] for r in combined_records)),
        "combined_total_tokens": int(
            sum(r["tokens_in"] + r["tokens_out"] for r in combined_records)
        ),
        "wall_clock_s": round(time.time() - wall_start, 3),
        "errors": int(sum(bool(r.get("error")) for r in wiki_records)),
    }
    SUMMARY_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log_line(log_handle, "SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log_handle.close()

    print("Combined:", COMBINED_JSONL)
    print("New scoring sheet:", NEW_EXPERT_CSV)
    print("Summary:", SUMMARY_JSON)


if __name__ == "__main__":
    main()
