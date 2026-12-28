# -*- coding: utf-8 -*-
import os
import time
import json
import re
import requests
import gradio as gr
from neo4j import GraphDatabase
from langchain_community.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from pyvis.network import Network
import html
import tempfile

from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# 0. Runtime configuration and timing
# ==========================================
NEO4J_URI = os.environ.get("NEO4J_URI", "")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "")
NEO4J_DATABASE_NAME = os.environ.get("NEO4J_DATABASE", "186a3125")
FAISS_DIR = os.environ.get("FAISS_DIR", ".")
REQUEST_TIMEOUT = float(os.environ.get("LLM_REQUEST_TIMEOUT", "180"))
MODEL_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "1"))
PROVENANCE_CONTEXT_MODE = (
    os.environ.get("PROVENANCE_CONTEXT", "full").strip().lower()
)
if PROVENANCE_CONTEXT_MODE not in {"full", "off"}:
    raise ValueError("PROVENANCE_CONTEXT must be either 'full' or 'off'.")
PROVENANCE_CONTEXT_ENABLED = PROVENANCE_CONTEXT_MODE == "full"
LOCAL_SCHEMA_FALLBACK = (
    os.environ.get("NEO4J_LOCAL_SCHEMA_FALLBACK", "0").strip() == "1"
)

_LLM_USAGE = {
    "successful_requests": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
}


def reset_llm_usage() -> None:
    for key in _LLM_USAGE:
        _LLM_USAGE[key] = 0


def snapshot_llm_usage() -> dict:
    return dict(_LLM_USAGE)


def _record_llm_usage(result) -> None:
    for generation_list in getattr(result, "generations", []) or []:
        for generation in generation_list:
            _LLM_USAGE["successful_requests"] += 1
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None) or {}
            if not usage:
                usage = (
                    getattr(message, "response_metadata", {}) or {}
                ).get("token_usage", {})
            _LLM_USAGE["prompt_tokens"] += int(
                usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
            )
            _LLM_USAGE["completion_tokens"] += int(
                usage.get(
                    "output_tokens", usage.get("completion_tokens", 0)
                )
                or 0
            )

PROVENANCE_KEYS = {
    "source_doc",
    "evidence_span",
    "evidence_text",
    "evidence",
    "provenance",
    "doc_id",
    "chunk_id",
    "sentence_index",
    "paragraph_index",
    "original_text",
    "text",
    "details",
}


def _strip_provenance(value):
    """Remove source/evidence fields from graph context recursively."""
    if isinstance(value, dict):
        return {
            key: _strip_provenance(item)
            for key, item in value.items()
            if str(key) not in PROVENANCE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_strip_provenance(item) for item in value]
    if hasattr(value, "items") and not isinstance(value, (str, bytes)):
        try:
            return _strip_provenance(dict(value))
        except Exception:
            return value
    return value


def _format_vector_context(documents):
    parts = []
    for doc in documents:
        title = (
            doc.metadata.get("title", "Unknown")
            if PROVENANCE_CONTEXT_ENABLED
            else "Retrieved domain passage"
        )
        parts.append(f"[{title}] {doc.page_content[:800]}")
    return "\n\n".join(parts)


class ProvenanceFilteredNeo4jGraph(Neo4jGraph):
    """Neo4j graph adapter that filters QA-visible provenance fields."""

    def __init__(self, source_graph):
        super().__init__(
            url=NEO4J_URI,
            username=NEO4J_USERNAME,
            password=NEO4J_PASSWORD,
            database=NEO4J_DATABASE_NAME,
            refresh_schema=False,
        )
        self.schema = source_graph.schema
        self.structured_schema = source_graph.structured_schema

    def query(self, query, params=None):
        result = super().query(query, params=params or {})
        return _strip_provenance(result)


def _refresh_graph_schema_without_apoc(target_graph):
    """Build the standard LangChain schema using Neo4j built-in procedures."""
    from langchain_community.graphs.neo4j_graph import _format_schema

    node_properties = target_graph.query(
        """
        CALL db.schema.nodeTypeProperties()
        YIELD nodeLabels, propertyName, propertyTypes
        WITH nodeLabels, collect(
          {property: propertyName, type: propertyTypes}
        ) AS properties
        RETURN {labels: nodeLabels, properties: properties} AS output
        """
    )
    relationship_properties = target_graph.query(
        """
        CALL db.schema.relTypeProperties()
        YIELD relType, propertyName, propertyTypes
        WITH relType, collect(
          {property: propertyName, type: propertyTypes}
        ) AS properties
        RETURN {type: relType, properties: properties} AS output
        """
    )
    relationships = target_graph.query(
        """
        MATCH (a)-[r]->(b)
        WITH labels(a) AS start_labels, type(r) AS rel_type, labels(b) AS end_labels
        UNWIND start_labels AS start_label
        UNWIND end_labels AS end_label
        RETURN DISTINCT {
          start: start_label,
          type: rel_type,
          end: end_label
        } AS output
        """
    )
    target_graph.structured_schema = {
        "node_props": {
            "|".join(item["output"]["labels"]): item["output"]["properties"]
            for item in node_properties
        },
        "rel_props": {
            item["output"]["type"]: item["output"]["properties"]
            for item in relationship_properties
        },
        "relationships": [item["output"] for item in relationships],
        "metadata": {"constraint": [], "index": []},
    }
    target_graph.schema = _format_schema(
        target_graph.structured_schema, False
    )

VALID_TIER_MODES = {
    "full",
    "graph_only",
    "graph_vector",
    "vector_only",
    "vector_first",
}
TIER_MODE = os.environ.get("TIER_MODE", "full").strip().lower()
if TIER_MODE not in VALID_TIER_MODES:
    raise ValueError(
        "Unsupported TIER_MODE %r; expected one of %s"
        % (TIER_MODE, ", ".join(sorted(VALID_TIER_MODES)))
    )

VECTOR_JUDGE_PROMPT = """You are an authoritative environmental engineering expert. 

Your task is to answer the user's question '{question}' based ONLY on the provided documents.

[CRITICAL RULES]:

1. ENTITY TYPE ISOLATION (CRITICAL): Strictly match the requested entity type. If the user asks for 'ControlTech' or technologies, ONLY output equipment or treatment methods (e.g., RTO, Scrubbers, Activated Carbon). DO NOT output chemical species as technologies.
2. ADAPTIVE SCOPE FOCUS: 
   - IF the user's question explicitly mentions a specific industry (e.g., "steel"), filter out irrelevant industries.
   - IF the question is GENERAL (e.g., "Which sources release Methane?", "Common VOC control technologies"), you MUST synthesize a broad answer encompassing ALL relevant industries found in the documents (e.g., Landfills, Natural Gas, Steel) and categorize them clearly.
3. DATA SYNTHESIS: Provide a summarized, professional answer based on what IS available. Group species, sources, or technologies logically with bullet points.
4. ESCAPE HATCH: ONLY if the documents have absolutely ZERO relation to the specific entity type requested, you MUST reply exactly with: 'PASS'

Documents:
{context}

Professional Answer:"""

_STAGE_TIMINGS = {}
LAST_STAGE_TIMING = {}


def _reset_stage_timing():
    global _STAGE_TIMINGS
    _STAGE_TIMINGS = {}


def _add_stage_ms(name, elapsed_ms):
    _STAGE_TIMINGS[name] = float(_STAGE_TIMINGS.get(name, 0.0)) + elapsed_ms


def _add_stage_count(name):
    _STAGE_TIMINGS[name] = int(_STAGE_TIMINGS.get(name, 0)) + 1


def _prompt_text(value):
    try:
        if hasattr(value, "to_messages"):
            return "\n".join(str(message.content) for message in value.to_messages())
    except Exception:
        pass
    return str(value)


def _classify_llm_call(value):
    text = _prompt_text(value)
    if "You are a Neo4j Cypher expert" in text:
        return "cypher_generation"
    if "Please synthesize a highly professional" in text:
        return "qa_generation"
    if (
        "based ONLY on the provided documents" in text
        or "Your task is to answer the user's question" in text
    ):
        return "vector_answer"
    if "Extract a core noun from the following sentence" in text:
        return "wikipedia_keyword"
    if "Summarize the following to answer" in text:
        return "wikipedia_summary"
    return "other"


def _snapshot_stage_timing():
    global LAST_STAGE_TIMING
    result = {
        key: round(value, 2) if isinstance(value, float) else value
        for key, value in _STAGE_TIMINGS.items()
    }
    graph_total = float(result.get("graph_chain_total_ms", 0.0))
    graph_llm = float(result.get("llm_cypher_generation_ms", 0.0)) + float(
        result.get("llm_qa_generation_ms", 0.0)
    )
    result["graph_db_and_chain_ms"] = round(max(0.0, graph_total - graph_llm), 2)
    LAST_STAGE_TIMING = result
    return result


class TimedChatOpenAI(ChatOpenAI):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("request_timeout", REQUEST_TIMEOUT)
        kwargs.setdefault("max_retries", MODEL_MAX_RETRIES)
        super().__init__(*args, **kwargs)

    def generate(
        self,
        messages,
        stop=None,
        callbacks=None,
        *,
        tags=None,
        metadata=None,
        run_name=None,
        run_id=None,
        **kwargs,
    ):
        label = _classify_llm_call(messages)
        started = time.perf_counter()
        _add_stage_count("llm_%s_calls" % label)
        try:
            result = super().generate(
                messages,
                stop=stop,
                callbacks=callbacks,
                tags=tags,
                metadata=metadata,
                run_name=run_name,
                run_id=run_id,
                **kwargs,
            )
            _record_llm_usage(result)
            return result
        finally:
            _add_stage_ms(
                "llm_%s_ms" % label,
                (time.perf_counter() - started) * 1000.0,
            )


# ==========================================
# 1. Database initialization
# ==========================================
graph = None
neo4j_driver = None
if TIER_MODE != "vector_only":
    try:
        neo4j_driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
            keep_alive=True,
            connection_timeout=15,
            max_connection_lifetime=180,
        )
        graph = Neo4jGraph(
            url=NEO4J_URI,
            username=NEO4J_USERNAME,
            password=NEO4J_PASSWORD,
            database=NEO4J_DATABASE_NAME,
            refresh_schema=False,
        )
        if LOCAL_SCHEMA_FALLBACK:
            _refresh_graph_schema_without_apoc(graph)
        else:
            graph.refresh_schema()
        print("✅ LangChain Graph RAG connected successfully!")
    except Exception as e:
        print(f"⚠️ Graph connection skipped (running in Vector/Web fallback mode): {e}")
        graph = None
        neo4j_driver = None


# ==========================================
# 2. Local vector database
# ==========================================
vectorstore = None
if TIER_MODE != "graph_only":
    try:
        print("🚀 Loading local environmental vector database (CPU mode)...")
        hf_embeddings = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        faiss_path = FAISS_DIR
        if (
            os.path.exists(os.path.join(faiss_path, "index.faiss"))
            and os.path.exists(os.path.join(faiss_path, "index.pkl"))
        ):
            vectorstore = FAISS.load_local(
                faiss_path,
                hf_embeddings,
                allow_dangerous_deserialization=True,
            )
            print("✅ Local Vector DB loaded successfully! 3-Tier Architecture Ready!")
        else:
            print("⚠️ Vector DB load failed: index.faiss or index.pkl not found.")
            vectorstore = None
    except Exception as e:
        print(f"⚠️ Vector DB load failed: {e}")
        vectorstore = None


# ==========================================
# 3. Original C1 prompts and graph chain
# ==========================================
def _is_not_found(text) -> bool:
    value = str(text).strip().strip('"').strip("'").rstrip(".").strip().lower()
    return value == "not found"


def _is_transient_graph_error(error: Exception) -> bool:
    message = str(error).lower()
    markers = (
        "defunct",
        "no data",
        "connection",
        "serviceunavailable",
        "sessionexpired",
        "failed to read",
        "read timed out",
    )
    return any(marker in message for marker in markers)


def _repair_cypher(cypher: str) -> str:
    repaired = str(cypher)
    pattern = re.compile(
        r"MATCH\s*\((\w+)\s*:\s*Process\)\s*-\s*\[\s*(\w*)\s*([^\]]*)\]\s*-\s*"
        r"\(\s*:\s*VOCSpecies\s*\)",
        flags=re.I,
    )
    match = pattern.search(repaired)
    if not match:
        return repaired
    process_var, relationship_var, relationship_body = match.groups()
    replacement = (
        f"MATCH ({process_var}:Process)-[{relationship_var}{relationship_body}]-(v:VOCSpecies)"
    )
    repaired = pattern.sub(replacement, repaired, count=1)
    if relationship_var:
        where_start = re.search(r"\bWHERE\b", repaired, flags=re.I)
        return_start = re.search(r"\bRETURN\b", repaired, flags=re.I)
        if where_start and return_start and return_start.start() > where_start.end():
            before = repaired[:where_start.end()]
            where_clause = repaired[where_start.end():return_start.start()]
            after = repaired[return_start.start():]
            where_clause = re.sub(
                rf"\b{re.escape(process_var)}\.name\b",
                "v.name",
                where_clause,
            )
            repaired = before + where_clause + after
        repaired = re.sub(
            rf"\b{re.escape(relationship_var)}\.name\b",
            "v.name",
            repaired,
        )
        repaired = re.sub(
            rf"\b{re.escape(relationship_var)}\.evidence_span\b",
            "v.evidence_span",
            repaired,
        )
    _add_stage_count("cypher_repair_count")
    print("🛠️ Repaired anonymous VOCSpecies Cypher target.")
    return repaired


def _build_graph_chain(api_key: str, base_url: str):
    llm_kwargs = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "openai_api_key": api_key,
    }
    if base_url and base_url.strip():
        llm_kwargs["base_url"] = base_url.strip()
    llm = TimedChatOpenAI(**llm_kwargs)

    cypher_template = """You are a Neo4j Cypher expert. Convert the user's question into a Cypher query.
    Use only the provided schema. Do NOT wrap the Cypher query in markdown block formatting (e.g. ```cypher ... ```). 
    Just return the raw Cypher query string.
    
    [CRITICAL RULES FOR THIS SPECIFIC GRAPH]:
    1. STRICT RELATIONSHIPS: NEVER invent relationship types. For example, a Process always -[:EMITS]-> a VOCSpecies. NEVER use made-up relationships like `[:PARTICIPATES_IN]`. If you don't know the exact relationship, omit it and just query the node directly, or use a generic relationship `-[r]-`.
    2. FUZZY MATCHING & ATTRIBUTES (CRITICAL TYPE CASTING): NEVER use exact matching. ALWAYS use case-insensitive fuzzy matching. Because database property types may vary (some might be arrays or numbers), you MUST wrap properties in `toString()` before using `toLower()`. 
    Example: `WHERE toLower(toString(n.name)) CONTAINS "pmf" OR toLower(toString(n.evidence_span)) CONTAINS "pmf"`.
    3. AVOID OVER-CONSTRAINING: Do NOT chain multiple `AND` conditions on names. If searching for "aromatic hydrocarbons in coking", focus on extracting EVERYTHING related to coking: `MATCH (p:Process)-[:EMITS]->(v:VOCSpecies) WHERE toLower(toString(p.name)) CONTAINS "coking" RETURN...` and let the QA model filter the aromatics later.
    4. RETURN CLEAN DICTIONARIES (CRITICAL): Do NOT return the raw entire node. Construct a clean dictionary in your RETURN statement containing ONLY the entity's name and its detailed text/evidence. 
    Example: `RETURN p.name AS Process, {{name: v.name, details: coalesce(v.evidence_span, "No details")}} AS Data`.
    5. PREVENT TRUNCATION: ALWAYS append "LIMIT 100" to the end of your Cypher queries.
    6. CONTEXT ISOLATION: If the Question contains "--- PREVIOUS CONTEXT ---", you MUST entirely IGNORE that part when generating Cypher. Extract entities ONLY from the "--- CURRENT QUESTION ---".
    7. NO POST-PROCESSING OR CONDITIONAL LOGIC: NEVER use `UNION`, `CASE WHEN`, or `count(*)` to format string responses (e.g., returning 'None recorded' if empty). Your ONLY job is to write a simple MATCH/RETURN query to fetch data. The downstream QA model will handle text formatting and empty states.
    8. SINGLE STATEMENT ONLY (CRITICAL): NEVER return multiple Cypher statements separated by semicolons (`;`). You MUST return exactly ONE single Cypher statement per request. If you need to fetch multiple different entity types (e.g., both VOCs and ControlTech), you MUST use `OPTIONAL MATCH` within a single query, NOT multiple queries.
    
    Schema:
    {schema}
    
    Question:
    {question}
    
    Cypher query:"""
    cypher_prompt = PromptTemplate(
        template=cypher_template,
        input_variables=["schema", "question"],
    )

    qa_template = """You are an authoritative environmental engineering and materials science expert.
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
    Example Format: "- [Technology Name] – effective for mitigating [Specific VOCs, e.g., halohydrocarbons, BTX]."
    DO NOT just list the technology without explaining its target pollutants.
    Context: {context}
    Question: {question}
    
    Professional Answer:"""
    qa_prompt = PromptTemplate(
        template=qa_template,
        input_variables=["context", "question"],
    )

    chain_graph = (
        graph
        if PROVENANCE_CONTEXT_ENABLED
        else ProvenanceFilteredNeo4jGraph(graph)
    )
    chain = GraphCypherQAChain.from_llm(
        cypher_llm=llm,
        qa_llm=llm,
        graph=chain_graph,
        verbose=True,
        cypher_prompt=cypher_prompt,
        qa_prompt=qa_prompt,
        allow_dangerous_requests=True,
        top_k=100,
    )
    chain.cypher_query_corrector = _repair_cypher
    return chain


_GRAPH_CHAIN_CACHE = {}


def _reconnect_graph():
    global graph, neo4j_driver
    if neo4j_driver is not None:
        try:
            neo4j_driver.close()
        except Exception:
            pass
    neo4j_driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        keep_alive=True,
        connection_timeout=15,
        max_connection_lifetime=180,
    )
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE_NAME,
        refresh_schema=False,
    )
    if LOCAL_SCHEMA_FALLBACK:
        _refresh_graph_schema_without_apoc(graph)
    else:
        graph.refresh_schema()
    _GRAPH_CHAIN_CACHE.clear()
    return graph


def get_graph_chain(api_key: str, base_url: str):
    key = (api_key, base_url or "")
    if key in _GRAPH_CHAIN_CACHE:
        _add_stage_count("graph_chain_cache_hits")
        return _GRAPH_CHAIN_CACHE[key]
    started = time.perf_counter()
    chain = _build_graph_chain(api_key, base_url)
    _GRAPH_CHAIN_CACHE[key] = chain
    _add_stage_ms(
        "graph_chain_build_ms",
        (time.perf_counter() - started) * 1000.0,
    )
    _add_stage_count("graph_chain_cache_misses")
    return chain


# ==========================================
# 4. Wikipedia transport compatibility
# ==========================================
def _wiki_lookup(query, top_k=2, timeout=20):
    headers = {"User-Agent": "Chat-ISV/1.0 (academic research)"}
    api = "https://en.wikipedia.org/w/api.php"
    response = requests.get(
        api,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": top_k,
        },
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    hits = response.json().get("query", {}).get("search", [])
    texts = []
    for hit in hits:
        title = hit.get("title", "")
        if not title:
            continue
        page_response = requests.get(
            api,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exintro": 1,
                "redirects": 1,
                "titles": title,
                "format": "json",
            },
            headers=headers,
            timeout=timeout,
        )
        page_response.raise_for_status()
        for _, page in page_response.json().get("query", {}).get("pages", {}).items():
            extract = page.get("extract", "")
            if extract:
                texts.append("[%s] %s" % (title, extract[:800]))
    return "\n\n".join(texts)


class DirectWikipediaQueryRun:
    def __init__(self, top_k_results=2):
        self.top_k_results = top_k_results

    def run(self, query):
        started = time.perf_counter()
        try:
            try:
                text = _wiki_lookup(query, top_k=self.top_k_results)
            except Exception as exc:
                print(f"Wikipedia lookup failed: {exc}")
                text = ""
            return text if text else "No good Wikipedia Results found."
        finally:
            _add_stage_ms(
                "wikipedia_api_ms",
                (time.perf_counter() - started) * 1000.0,
            )


# ==========================================
# 5. Dynamic graph visualization
# ==========================================
def generate_vis_subgraph_html(message, api_key, base_url):
    if not neo4j_driver:
        return "⚠️ Database not connected"
    if not api_key or not api_key.startswith("sk-"):
        return "<h3>⚠️ API Key missing, unable to generate visualization</h3>"
    try:
        llm_kwargs = {
            "model": "gpt-4o-mini",
            "temperature": 0,
            "openai_api_key": api_key,
        }
        if base_url and base_url.strip():
            llm_kwargs["base_url"] = base_url.strip()
        llm = TimedChatOpenAI(**llm_kwargs)
        prompt = f"Please extract the [single most] core entity noun from the following user question (e.g., chemical substances like 'CH4', 'Methane', 'Toluene', or technical equipment like 'vacuum pump', 'PDMS'). Output ONLY this word, and absolutely do NOT include any other punctuation or explanatory content! Question: {message}"
        keyword = llm.invoke(prompt).content.strip()
    except Exception as e:
        keyword = message
        print(f"Keyword extraction failed: {e}")
    if not keyword:
        keyword = message

    print(f"🔍 Extracted graph keyword for visualization: {keyword}")
    vis_cypher = f"""
    MATCH (core_entity)
    WHERE toLower(core_entity.name) CONTAINS toLower('{keyword}') OR toLower(core_entity.id) CONTAINS toLower('{keyword}') OR toLower(core_entity.canonical_name) CONTAINS toLower('{keyword}')
    MATCH (core_entity)-[r]-(neighbor)
    RETURN core_entity, r, neighbor
    LIMIT 60
    """
    color_map = {
        "ControlTech": "#F7819F",
        "VOCSpecies": "#81BEF7",
        "EmissionSource": "#F5D76E",
        "Process": "#ABEBC6",
        "Chunk": "#E5E7E9",
        "Method": "#D7BDE2",
    }
    nodes = {}
    edges = []
    try:
        with neo4j_driver.session(database=NEO4J_DATABASE_NAME) as session:
            result = session.run(vis_cypher)
            for record in result:
                core_node = record["core_entity"]
                rel = record["r"]
                neighbor_node = record["neighbor"]
                core_id = core_node.element_id
                if core_id not in nodes:
                    core_label = list(core_node.labels)[0]
                    core_name = core_node.get("name", core_node.get("id", "Unknown"))
                    nodes[core_id] = {
                        "id": core_id,
                        "label": core_name,
                        "title": f"Label: {core_label}\n{json.dumps(dict(core_node), indent=2, ensure_ascii=False)}",
                        "color": color_map.get(core_label, "#D2E5FF"),
                    }
                neighbor_id = neighbor_node.element_id
                if neighbor_id not in nodes:
                    neighbor_label = list(neighbor_node.labels)[0]
                    if neighbor_label == "Chunk":
                        raw_name = neighbor_node.get("text", "")[:12] + "..."
                    else:
                        raw_name = neighbor_node.get("name", neighbor_node.get("id", "Unknown"))
                    nodes[neighbor_id] = {
                        "id": neighbor_id,
                        "label": raw_name,
                        "title": f"Label: {neighbor_label}\n{json.dumps(dict(neighbor_node), indent=2, ensure_ascii=False)}",
                        "color": color_map.get(neighbor_label, "#D2E5FF"),
                    }
                edges.append(
                    (
                        rel.start_node.element_id,
                        rel.end_node.element_id,
                        rel.type,
                    )
                )
    except Exception as e:
        print(f"❌ Visualization query failed: {str(e)}")
        return f"<h3>❌ Visualization relation query failed: {str(e)}</h3>"

    if not nodes:
        return f"<h3>⚠️ Search complete, but no relational network found for visualization.</h3><p>💡 AI extracted core keyword: <b>[{keyword}]</b>. It's possible this entity is an isolated node in the database, or lacks direct 1st-degree relational nodes.</p>"

    net = Network(
        height="600px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#333333",
        notebook=False,
    )
    for node_data in nodes.values():
        net.add_node(
            node_data["id"],
            label=node_data["label"],
            title=node_data["title"],
            color=node_data["color"],
        )
    for edge in edges:
        net.add_edge(edge[0], edge[1], label=edge[2], width=1, color="#DDDDDD")
    net.toggle_physics(True)
    net.set_options(
        """
    var options = {
      "interaction": {
        "hover": true,
        "hoverConnectedEdges": true
      }
    }
    """
    )
    path = tempfile.mktemp(suffix=".html")
    net.save_graph(path)
    with open(path, "r", encoding="utf-8") as handle:
        html_content = handle.read()
    escaped_html = html.escape(html_content)
    return f'<iframe style="width: 100%; height: 600px; border: none;" srcdoc="{escaped_html}"></iframe>'


# ==========================================
# 6. Three-tier Q&A
# ==========================================
def answer_question(message, history, api_key, base_url):
    _reset_stage_timing()
    formatted_history = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "AI"
        content = msg["content"]
        if isinstance(content, str):
            if (
                not content.startswith("🧠 [1/3]")
                and not content.startswith("📖 [2/3]")
                and not content.startswith("🌐 [3/3]")
            ):
                formatted_history += f"[{role}]: {content}\n\n"
        elif isinstance(content, (list, tuple)):
            formatted_history += f"[{role}]: [multimodal or file content]\n\n"

    history.append({"role": "user", "content": message})
    if not api_key or not api_key.startswith("sk-"):
        history.append(
            {
                "role": "assistant",
                "content": "⚠️ Please ensure a valid LLM API Key is entered above.",
            }
        )
        yield history
        return
    if graph is None and TIER_MODE != "vector_only":
        history.append(
            {
                "role": "assistant",
                "content": "⚠️ Graph database connection failed, please check environment variables.",
            }
        )
        yield history
        return

    if TIER_MODE == "vector_first":
        try:
            final_answer, _, _ = answer_question_vector_first(
                message, api_key, base_url
            )
        except Exception as e:
            final_answer = "System Error: %s" % e
        history.append({"role": "assistant", "content": final_answer})
        yield history
        _snapshot_stage_timing()
        return

    llm_kwargs = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "openai_api_key": api_key,
    }
    if base_url and base_url.strip():
        llm_kwargs["base_url"] = base_url.strip()
    llm = TimedChatOpenAI(**llm_kwargs)
    enhanced_query = (
        f"--- PREVIOUS CONTEXT ---\n{formatted_history.strip()}"
        f"\n\n--- CURRENT QUESTION ---\n{message}"
        if formatted_history.strip()
        else message
    )

    final_answer = "Not found"
    local_hit = False

    if TIER_MODE != "vector_only":
        try:
            history.append(
                {
                    "role": "assistant",
                    "content": "🧠 [1/3] Querying Neo4j Knowledge Graph for industry logic...",
                }
            )
            yield history
            for graph_attempt in range(1, 4):
                try:
                    chain = get_graph_chain(api_key, base_url)
                    started = time.perf_counter()
                    try:
                        response = chain.invoke({"query": enhanced_query})
                        final_answer = response["result"]
                        break
                    finally:
                        _add_stage_ms(
                            "graph_chain_total_ms",
                            (time.perf_counter() - started) * 1000.0,
                        )
                except Exception as graph_exc:
                    if (
                        graph_attempt >= 3
                        or not _is_transient_graph_error(graph_exc)
                    ):
                        raise
                    _add_stage_count("graph_retry_count")
                    print(
                        "Graph connection retry %d/2 after: %s"
                        % (
                            graph_attempt,
                            str(graph_exc)[:240].replace("\n", " "),
                        )
                    )
                    _reconnect_graph()
        except Exception as e:
            print(f"Graph tier error: {e}")
            final_answer = "Not found"

    if TIER_MODE != "graph_only" and _is_not_found(final_answer):
        history[-1]["content"] = (
            "📖 [2/3] Graph missed. Utilizing high-dimensional semantic "
            "search on the local vector database..."
        )
        yield history
        try:
            if vectorstore:
                started = time.perf_counter()
                try:
                    docs = vectorstore.similarity_search(message, k=8)
                finally:
                    _add_stage_ms(
                        "vector_retrieval_ms",
                        (time.perf_counter() - started) * 1000.0,
                    )
                if docs:
                    history[-1]["content"] += (
                        f"\n\n*🔍 Retrieved {len(docs)} local documents, "
                        "evaluating relevance...*"
                    )
                    yield history
                    local_context = _format_vector_context(docs)
                    judge_prompt = VECTOR_JUDGE_PROMPT.replace(
                        "{question}", message
                    ).replace("{context}", local_context)
                    local_answer = llm.invoke(judge_prompt).content.strip()
                    if local_answer.upper() != "PASS" and not local_answer.upper().startswith("PASS"):
                        final_answer = (
                            "**📚 [Local DB] Answer formulated based on "
                            "domain-specific literature:**\n\n"
                            f"{local_answer}"
                        )
                        local_hit = True
                    else:
                        history[-1]["content"] += (
                            "\n\n*⚠️ Local documents evaluated as completely "
                            "irrelevant by the LLM (PASS triggered). "
                            "Insufficient context.*"
                        )
                        yield history
                else:
                    history[-1]["content"] += (
                        "\n\n*⚠️ No relevant segments retrieved from the local database.*"
                    )
                    yield history
        except Exception as e:
            print(f"Vector tier error: {e}")

    if TIER_MODE == "full" and not local_hit and _is_not_found(final_answer):
        history[-1]["content"] += "\n\n🌐 [3/3] Calling Wikipedia API for global knowledge fallback..."
        yield history
        try:
            wiki_tool = DirectWikipediaQueryRun(top_k_results=2)
            wiki_kw = llm.invoke(
                f"Extract a core noun from the following sentence: {message}"
            ).content.strip()
            wiki_res = wiki_tool.run(wiki_kw)
            if "No good" not in wiki_res:
                summary = llm.invoke(
                    f"Summarize the following to answer '{message}': {wiki_res}"
                ).content
                final_answer = f"**🌐 [Web API] Global knowledge fallback:**\n\n{summary}"
            else:
                final_answer = "😔 Sorry, no relevant information was found across all three retrieval tiers."
        except Exception as e:
            final_answer = f"System Error: {e}"

    # Final answer is yielded once. Content is unchanged; the old per-character
    # demonstration loop was only a UI delay.
    history[-1]["content"] = final_answer
    yield history
    _snapshot_stage_timing()


def answer_question_vector_first(message, api_key, base_url):
    """Run vector -> graph -> Wikipedia with the latest optimized shared tiers."""
    _reset_stage_timing()
    if not api_key or not api_key.startswith("sk-"):
        raise ValueError("A valid API key is required.")
    if vectorstore is None:
        raise RuntimeError("The local vector database is not available.")
    if graph is None:
        raise RuntimeError("The Neo4j graph is not available.")

    llm_kwargs = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "openai_api_key": api_key,
    }
    if base_url and base_url.strip():
        llm_kwargs["base_url"] = base_url.strip()
    llm = TimedChatOpenAI(**llm_kwargs)
    details = {
        "vector_documents": 0,
        "vector_pass": False,
        "vector_error": "",
        "graph_error": "",
        "wikipedia_error": "",
        "wikipedia_sources": [],
        "stage_timing": {},
    }

    def finish(answer, route):
        details["stage_timing"] = _snapshot_stage_timing()
        return answer, route, details

    # Tier 1: local external vector database.
    try:
        started = time.perf_counter()
        try:
            docs = vectorstore.similarity_search(message, k=8)
        finally:
            _add_stage_ms(
                "vector_retrieval_ms",
                (time.perf_counter() - started) * 1000.0,
            )
        details["vector_documents"] = len(docs)
        if docs:
            local_context = _format_vector_context(docs)
            judge_prompt = VECTOR_JUDGE_PROMPT.replace(
                "{question}", message
            ).replace("{context}", local_context)
            candidate = llm.invoke(judge_prompt).content.strip()
            if candidate.upper() == "PASS" or candidate.upper().startswith("PASS"):
                details["vector_pass"] = True
            else:
                return finish(candidate, "vector")
    except Exception as exc:
        details["vector_error"] = str(exc)

    # Tier 2: graph retrieval and generation.
    try:
        graph_answer = "Not found"
        for graph_attempt in range(1, 4):
            try:
                started = time.perf_counter()
                try:
                    graph_response = get_graph_chain(api_key, base_url).invoke(
                        {"query": message}
                    )
                    graph_answer = str(
                        graph_response.get("result", "Not found")
                    ).strip()
                    break
                finally:
                    _add_stage_ms(
                        "graph_chain_total_ms",
                        (time.perf_counter() - started) * 1000.0,
                    )
            except Exception as graph_exc:
                if (
                    graph_attempt >= 3
                    or not _is_transient_graph_error(graph_exc)
                ):
                    raise
                _add_stage_count("graph_retry_count")
                print(
                    "Graph connection retry %d/2 after: %s"
                    % (
                        graph_attempt,
                        str(graph_exc)[:240].replace("\n", " "),
                    )
                )
                _reconnect_graph()
        if not _is_not_found(graph_answer) and graph_answer:
            return finish(graph_answer, "graph")
    except Exception as exc:
        details["graph_error"] = str(exc)

    # Tier 3: Wikipedia compatibility wrapper used by the latest HF code.
    try:
        wiki_keyword = llm.invoke(
            f"Extract a core noun from the following sentence: {message}"
        ).content.strip()
        wiki_tool = DirectWikipediaQueryRun(top_k_results=2)
        wiki_res = wiki_tool.run(wiki_keyword)
        if "No good" not in wiki_res:
            details["wikipedia_sources"] = [
                paragraph.split("]", 1)[0].lstrip("[")
                for paragraph in wiki_res.split("\n\n")
                if paragraph.startswith("[") and "]" in paragraph
            ]
            summary = llm.invoke(
                f"Summarize the following to answer '{message}': {wiki_res}"
            ).content
            return finish(summary, "wikipedia")
    except Exception as exc:
        details["wikipedia_error"] = str(exc)
        return finish("System Error: %s" % exc, "error")

    return finish("Not found", "not_found")


# ==========================================
# 7. UI
# ==========================================
custom_theme = gr.themes.Soft(
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    text_size=gr.themes.sizes.text_md,
)

with gr.Blocks() as demo:
    gr.Markdown("# 🌿 Chat-ISV: Intelligent Q&A System for VOCs in the Iron and Steel Industry")
    gr.Markdown(
        """**💡 Recommended Question Examples:**
    1. Which EmissionSources release Methane (CH4)?
    2. List common VOCs ControlTech, excluding laboratory equipment.
    3. What is the basic concept of Volatile Organic Compounds (VOCs)?
    4. What Methods in the graph can be used to observe VOCsSpecies?
    5. What specific VOC species are emitted from the iron and steel industry?"""
    )
    with gr.Row():
        api_key_input = gr.Textbox(
            label="🔑 OpenAI API Key",
            placeholder="sk-...",
            type="password",
            scale=1,
        )
        base_url_input = gr.Textbox(
            label="🌐 Base URL (Optional)",
            placeholder="",
            value=DEFAULT_BASE_URL,
            scale=1,
        )
    gr.Markdown("---")
    gr.Markdown("### 💬 Chat-ISV: Domain Knowledge LLM Assistant")
    chatbot_ui = gr.Chatbot(
        avatar_images=("user.jpg", "ai.jpg"),
        height=400,
        render=True,
    )
    msg_input = gr.Textbox(
        label="💬 Enter your professional question here and press Enter",
        placeholder="e.g.: Which emission sources release toluene?",
        lines=1,
        max_lines=3,
    )
    with gr.Row():
        submit_btn = gr.Button("🚀 Submit Question", variant="primary")
        clear_btn = gr.Button("🗑️ Clear Chat")
    gr.Markdown("---")
    gr.Markdown("### 🕸️ Dynamic Subgraph Network Navigation")
    gr.Markdown(
        "*(Note: Upon answering, this area generates a 1st-degree relational "
        "subgraph centered on the entities in your question. Supports zoom, "
        "drag, and highlight.)*"
    )
    html_vis_output = gr.HTML(
        value="<h3>💬 Please enter credentials above and send a question...</h3><p>The LLM will translate your question into query code and present a professional dynamic subgraph visualization here.</p>",
        height="600px",
        show_label=True,
        render=True,
    )
    gr.Markdown("---")
    gr.Markdown("### 🕸️ Graph Global Schema Details")
    schema_output = gr.Textbox(
        label="Current Graph Database Schema and Relational Distribution - Click to fetch Schema",
        lines=10,
        max_lines=20,
    )

    def get_schema():
        return graph.schema if graph else "⚠️ Database not connected"

    refresh_btn = gr.Button("🔄 Refresh Graph Schema")
    refresh_btn.click(fn=get_schema, outputs=schema_output)
    answer_event = msg_input.submit(
        fn=answer_question,
        inputs=[msg_input, chatbot_ui, api_key_input, base_url_input],
        outputs=[chatbot_ui],
    )
    answer_event.then(
        fn=generate_vis_subgraph_html,
        inputs=[msg_input, api_key_input, base_url_input],
        outputs=[html_vis_output],
    )
    answer_event.then(lambda: "", outputs=[msg_input])
    btn_event = submit_btn.click(
        fn=answer_question,
        inputs=[msg_input, chatbot_ui, api_key_input, base_url_input],
        outputs=[chatbot_ui],
    )
    btn_event.then(
        fn=generate_vis_subgraph_html,
        inputs=[msg_input, api_key_input, base_url_input],
        outputs=[html_vis_output],
    )
    btn_event.then(lambda: "", outputs=[msg_input])
    clear_btn.click(lambda: [], outputs=chatbot_ui, queue=False)
    clear_btn.click(lambda: "<h3>💬 Please send a question...</h3>", outputs=html_vis_output)


if __name__ == "__main__":
    demo.launch(
        theme=custom_theme,
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
