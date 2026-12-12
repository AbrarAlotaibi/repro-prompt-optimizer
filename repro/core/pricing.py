"""Per-run API dollar cost from token tallies (E0 instrumentation).

`CallAccounting` (repro.core.accounting) records prompt/completion tokens per role but not cost;
this module turns those token counts into a USD estimate with a per-model price table. It is
deliberately conservative:
  * Self-hosted providers (exllamav3 / transformers / vllm / ollama / local) cost $0 in API terms
    -- their real cost is GPU-hours, recorded separately in run_metadata.
  * A model absent from PRICES is reported as unpriced (tokens listed, cost null) -- never guessed.
  * The figure is a LOWER BOUND whenever the token tally is (some providers return no usage block);
    this propagates from the accounting snapshot's `tokens_are_lower_bound`.

Prices are USD per 1,000,000 tokens as (input, output), public list prices as of PRICE_TABLE_DATE.
THEY DRIFT -- verify against the provider before quoting costs in the paper, and add any model used.
Lives in repro.core (empty __init__, no algorithm/client imports) so any layer can use it safely.
"""

PRICE_TABLE_DATE = "2026-11-29"

# USD per 1e6 tokens: (input, output). Matched by normalised substring (see _price_for).
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}

# Providers that run on our own GPUs: no API dollar cost (their cost is GPU-hours instead).
SELF_HOSTED = {"exllamav3", "transformers", "vllm", "ollama", "local", ""}


def _price_for(model):
    """(input_per_1e6, output_per_1e6) for a model id by longest-substring match, or None."""
    if not model:
        return None
    m = str(model).lower()
    for key in sorted(PRICES, key=len, reverse=True):   # longest first: gpt-4o-mini before gpt-4o
        if key in m:
            return PRICES[key]
    return None


def compute_cost(accounting_snapshot, role_models):
    """Dollar cost from an accounting snapshot (CallAccounting.snapshot()).

    role_models: {role: (model_name, provider)} for the priced roles (target/judge/reflective).
    Returns a JSON-serialisable dict: per-role cost, total, the unpriced list, lower-bound flag.
    """
    by_role = {}
    total = 0.0
    unpriced = []
    for role, (model, provider) in role_models.items():
        bucket = accounting_snapshot.get(role) or {}
        try:
            pt = int(bucket.get("prompt_tokens", 0) or 0)
            ct = int(bucket.get("completion_tokens", 0) or 0)
        except (TypeError, ValueError):
            pt, ct = 0, 0
        prov = (provider or "").lower()
        if prov in SELF_HOSTED:
            by_role[role] = {"model": model, "provider": provider, "self_hosted": True,
                             "usd": 0.0, "prompt_tokens": pt, "completion_tokens": ct}
            continue
        price = _price_for(model)
        if price is None:
            by_role[role] = {"model": model, "provider": provider, "usd": None,
                             "unpriced": True, "prompt_tokens": pt, "completion_tokens": ct}
            if pt or ct:
                unpriced.append({"role": role, "model": model, "provider": provider})
            continue
        usd = (pt / 1e6) * price[0] + (ct / 1e6) * price[1]
        by_role[role] = {"model": model, "provider": provider, "usd": round(usd, 6),
                         "prompt_tokens": pt, "completion_tokens": ct,
                         "price_per_1e6": {"input": price[0], "output": price[1]}}
        total += usd
    return {
        "total_usd": round(total, 6),
        "by_role": by_role,
        "unpriced": unpriced,
        "tokens_are_lower_bound": bool(accounting_snapshot.get("tokens_are_lower_bound", False)),
        "price_table_date": PRICE_TABLE_DATE,
    }
