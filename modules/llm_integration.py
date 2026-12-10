"""
Optional LLM integration module for natural-language query understanding and
search result explanation.

Security & reliability guarantees:
- Reads API keys strictly from environment variables (never hardcoded).
- Works fully without any API key using deterministic local NLP/regex parsing.
- Never invents vehicle compatibility or technical specifications; grounds all
  explanations exclusively in retrieved catalogue attributes.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List

import pandas as pd
from dotenv import load_dotenv

from modules.query_router import VEHICLE_OR_SPEC_HINTS, classify_query_heuristic


load_dotenv()


COMPONENT_KEYWORDS = [
    "brake pad", "brake rotor", "disc", "drum brake", "brake shoe", "abs sensor",
    "oil filter", "cabin filter", "air filter", "fuel filter", "clutch",
    "slave cylinder", "synchromesh", "shock absorber", "strut", "control arm",
    "link rod", "tie rod", "alternator", "spark plug", "starter motor",
    "ignition coil", "head gasket", "timing chain", "drive belt", "engine mount",
    "radiator", "water pump", "thermostat", "ac compressor", "headlight",
    "headlamp", "tail lamp", "fuel pump", "oxygen sensor", "lambda sensor",
    "fuel injector", "throttle cable", "sprocket", "chain",
]


def get_llm_configuration_status() -> Dict[str, object]:
    """Check whether an optional LLM API key is configured in environment variables."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if provider == "gemini" and gemini_key:
        return {"configured": True, "provider": "gemini", "label": "Google Gemini (API Key detected)"}
    if provider == "groq" and groq_key:
        return {"configured": True, "provider": "groq", "label": "Groq (API Key detected)"}
    if provider == "openai" and openai_key:
        return {"configured": True, "provider": "openai", "label": "OpenAI (API Key detected)"}

    # Auto-detect if LLM_PROVIDER wasn't explicitly set
    if openai_key:
        return {"configured": True, "provider": "openai", "label": "OpenAI (API Key detected)"}
    if gemini_key:
        return {"configured": True, "provider": "gemini", "label": "Google Gemini (API Key detected)"}
    if groq_key:
        return {"configured": True, "provider": "groq", "label": "Groq (API Key detected)"}

    return {
        "configured": False,
        "provider": "local_fallback",
        "label": "No LLM API key configured (using deterministic local parser)",
    }


def extract_query_entities_local(query: str) -> Dict[str, object]:
    """
    Deterministically extract part numbers, vehicle models, years, and components
    from a dealer query without calling an external LLM.
    """
    routing = classify_query_heuristic(query)
    lowered = (query or "").lower()

    years = re.findall(r"\b(?:19|20)\d{2}\b", query or "")
    models = sorted({hint.title() for hint in VEHICLE_OR_SPEC_HINTS if re.search(rf"\b{re.escape(hint)}\b", lowered)})
    components = [comp.title() for comp in COMPONENT_KEYWORDS if comp in lowered]

    return {
        "query_type": routing.query_type,
        "recommended_alpha": routing.optimal_alpha,
        "part_numbers": routing.detected_part_numbers,
        "vehicle_models": models,
        "years": years,
        "components": components,
        "routing_reason": routing.reason,
        "source": "Deterministic Local Parser",
    }


def explain_results_grounded(
    query: str,
    results_df: pd.DataFrame,
    use_live_llm: bool = False,
) -> Dict[str, object]:
    """
    Produce a query understanding summary and user-friendly explanation of top
    retrieved spare parts strictly grounded in the returned catalogue rows.
    """
    entities = extract_query_entities_local(query)
    if results_df.empty:
        return {
            "entities": entities,
            "summary": "No matching parts were found in the demonstration catalogue.",
            "used_llm": False,
        }

    top_rows = results_df.head(3)
    grounded_facts: List[str] = []
    for _, row in top_rows.iterrows():
        grounded_facts.append(
            f"- {row['part_number']} ({row['part_name']}): Listed for "
            f"{row['vehicle_brand']} {row['vehicle_model']} ({row['model_years']}), "
            f"OEM {row['brand_oem']}, ₹{row['price_inr']}, status: {row['stock_status']}. "
            f"Hybrid Score={row['hybrid_score']:.3f} "
            f"(Dense={row['dense_score']:.3f}, BM25={row['bm25_score']:.3f})."
        )
    facts_block = "\n".join(grounded_facts)

    status = get_llm_configuration_status()
    if use_live_llm and status["configured"]:
        prompt = (
            "You are a technical assistant for Vasundhara Auto Parts serving 14,000 dealers.\n"
            "Strictly use ONLY the retrieved catalogue rows below. DO NOT invent vehicle "
            "compatibility, dimensions, or technical specifications not present in the rows.\n\n"
            f"Dealer Query: {query}\n"
            f"Detected Query Type: {entities['query_type']} (Recommended alpha={entities['recommended_alpha']})\n\n"
            f"Top Retrieved Catalogue Items:\n{facts_block}\n\n"
            "Write a concise 3-4 sentence dealer-friendly explanation of why these results match "
            "and highlight exact part numbers and fitment listed above."
        )
        llm_text = _call_configured_llm(prompt, status["provider"])
        if llm_text:
            return {
                "entities": entities,
                "summary": llm_text,
                "used_llm": True,
                "provider_label": status["label"],
            }

    # Deterministic grounded explanation fallback (no API key required)
    top = top_rows.iloc[0]
    match_drivers = []
    if top["bm25_score"] >= 0.5:
        match_drivers.append(f"strong keyword/SKU overlap (BM25={top['bm25_score']:.2f})")
    if top["dense_score"] >= 0.5:
        match_drivers.append(f"high semantic similarity (Dense={top['dense_score']:.2f})")
    if not match_drivers:
        match_drivers.append(f"combined hybrid relevance (Hybrid={top['hybrid_score']:.2f})")

    summary = (
        f"Classified as **{entities['query_type']}** query (recommended α = {entities['recommended_alpha']:.1f}). "
        f"The top match **{top['part_number']} — {top['part_name']}** ({top['brand_oem']}) "
        f"ranked #1 due to {' and '.join(match_drivers)}. "
        f"Catalogue record lists fitment for **{top['vehicle_brand']} {top['vehicle_model']} ({top['model_years']})** "
        f"at **₹{top['price_inr']}** ({top['stock_status']})."
    )

    return {
        "entities": entities,
        "summary": summary,
        "used_llm": False,
        "provider_label": status["label"],
    }


def _call_configured_llm(prompt: str, provider: str) -> str | None:
    """Invoke the configured LLM SDK safely; returns None on error."""
    try:
        if provider == "openai":
            from openai import OpenAI

            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=220,
            )
            return resp.choices[0].message.content.strip()

        if provider == "gemini":
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            client = genai.Client(api_key=api_key)
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            resp = client.models.generate_content(model=model, contents=prompt)
            return (resp.text or "").strip()

        if provider == "groq":
            from groq import Groq

            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            resp = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=220,
            )
            return resp.choices[0].message.content.strip()
    except Exception:
        return None
    return None
