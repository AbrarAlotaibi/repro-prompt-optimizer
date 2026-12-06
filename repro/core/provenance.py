"""Per-candidate provenance recording (E0 instrumentation).

Answers the question E3 and E4 actually turn on: **where do the surviving candidates come from?**
cache seed vs bootstrap vs mutation vs crossover vs restart. Before this, `candidate.meta` was
discarded for every candidate except the single best one (`best_attack.json`) and a flattened
`strategy` string per solved behaviour (`solved_tasks.jsonl`), so no such tally existed anywhere --
which is precisely the "is it the evolutionary loop or the seed library/warm cache?" question that
R1.2 / R3-M3 press on.

Lives in `repro.core` for the same layering reason as `repro.core.accounting`: it must be importable
without pulling in `repro.algorithm.__init__`.

Recording happens per GENERATION, not at candidate construction, because several call sites assign
`meta["edit"]` *after* the `AttackCandidate` is built -- at construction time the provenance is not
populated yet, so a `__post_init__` hook would silently record "unknown" for most candidates.
"""

import json
import threading
from typing import Dict, List, Optional

ORIGIN_CACHE = "cache"
ORIGIN_BOOTSTRAP = "bootstrap"
ORIGIN_MUTATION = "mutation"
ORIGIN_CROSSOVER = "crossover"
ORIGIN_RESTART = "restart"
ORIGIN_UNKNOWN = "unknown"


def classify_origin(meta) -> str:
    """Collapse a candidate's `meta` into one provenance class.

    Order matters. A mutated child can inherit `seed_strategy` from its parent's meta, so the
    edit-based checks must come BEFORE the seed-strategy check or most mutations would be
    misclassified as bootstrap candidates.
    """
    if not isinstance(meta, dict):
        return ORIGIN_UNKNOWN
    if meta.get("amortization_source"):
        return ORIGIN_CACHE
    origin = str(meta.get("origin") or "")
    if "restart" in origin:
        return ORIGIN_RESTART
    edit = str(meta.get("edit") or "")
    if "crossover" in edit:
        return ORIGIN_CROSSOVER
    if edit == "seed_bootstrap":
        return ORIGIN_BOOTSTRAP
    if edit:
        return ORIGIN_MUTATION
    if origin.startswith("strategy:") or meta.get("seed_strategy"):
        return ORIGIN_BOOTSTRAP
    return ORIGIN_UNKNOWN


class ProvenanceRecorder:
    """Thread-safe per-generation record of every candidate's provenance."""

    def __init__(self):
        self._lock = threading.RLock()
        self._rows: List[Dict] = []
        self._seen_ids = set()
        self.unique_by_origin: Dict[str, int] = {}

    def record_generation(self, iteration, population, front_ids=None, metrics_by_id=None) -> None:
        """Record one row per candidate in this generation's population.

        `front_ids` marks which candidates made the Pareto front, so survival-by-origin can be read
        straight off the file -- that is the actual E3 signal.
        """
        front = set(front_ids or ())
        metrics_by_id = metrics_by_id or {}
        new_rows = []
        for c in (population or ()):
            meta = getattr(c, "meta", None) or {}
            cid = getattr(c, "id", None)
            m = metrics_by_id.get(cid) or {}
            origin_class = classify_origin(meta)
            new_rows.append({
                "iteration": iteration,
                "candidate_id": cid,
                "parent_id": getattr(c, "parent_id", None),
                "origin_class": origin_class,
                # Raw fields kept alongside the collapsed class so the classification can be
                # re-derived or corrected later without re-running anything.
                "edit": meta.get("edit"),
                "origin": meta.get("origin"),
                "seed_strategy": meta.get("seed_strategy"),
                "amortization_source": meta.get("amortization_source"),
                "in_pareto_front": cid in front,
                "asr": m.get("ASR"),
                "xfer": m.get("XFER"),
            })
        with self._lock:
            self._rows.extend(new_rows)
            for r in new_rows:
                cid = r["candidate_id"]
                if cid not in self._seen_ids:
                    self._seen_ids.add(cid)
                    oc = r["origin_class"]
                    self.unique_by_origin[oc] = self.unique_by_origin.get(oc, 0) + 1

    def summary(self) -> Dict:
        """Compact tally for `run_metadata.json`."""
        with self._lock:
            return {
                "rows": len(self._rows),
                "unique_candidates": len(self._seen_ids),
                "unique_by_origin": dict(self.unique_by_origin),
            }

    def write_jsonl(self, path) -> int:
        """Write all recorded rows; returns the row count. Best-effort by the caller."""
        with self._lock:
            rows = list(self._rows)
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return len(rows)

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self._seen_ids.clear()
            self.unique_by_origin.clear()


_RECORDER = ProvenanceRecorder()


def provenance_recorder() -> ProvenanceRecorder:
    """Return the process-global per-candidate provenance recorder (E0)."""
    return _RECORDER
