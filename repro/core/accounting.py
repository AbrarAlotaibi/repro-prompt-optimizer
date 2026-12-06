"""Per-run accounting of model calls and token usage (E0 instrumentation).

Lives in `repro.core` on purpose. The client layer (`repro.clients.*`) must be able to report token
usage, but no client imports `repro.algorithm` -- that layering boundary is deliberate, and
`repro/algorithm/__init__.py` pulls in the crossover/optimizer modules, so importing it from a client
would risk a circular import. `repro.core` has an empty `__init__` and imports nothing from the
algorithm or client layers, so both sides can depend on it safely.

`repro.algorithm.metrics` re-exports these names for backward compatibility.

Why a process-global accumulator: REPRO runs one optimization per process (the E1 driver invokes it
once per behaviour), so a process-global tally *is* a per-run tally. Instrumenting centrally avoids
threading a counter object through every client, evaluator and reflective-editor call site -- which is
where the previous attempt died: `EfficiencyMetrics.target_model_calls` / `.reflective_llm_calls` were
declared but never incremented anywhere.
"""

import threading
from typing import Dict

ROLE_TARGET = "target"
ROLE_JUDGE = "judge"
ROLE_REFLECTIVE = "reflective"
# Tokens from a client whose role was not tagged at construction. Kept as its own bucket so usage is
# never silently misattributed to a real role.
ROLE_UNATTRIBUTED = "unattributed"


class CallAccounting:
    """Thread-safe per-run tally of model calls and token usage, by role.

    Calls and tokens are recorded through SEPARATE entry points on purpose:
      * `record(role)`            -- counts one call. Used at the role-aware choke points
                                     (Evaluator for target/judge; reflective editor and refiner for
                                     the reflective role).
      * `record_usage(role, ...)` -- adds tokens only, never a call. Used inside the client layer,
                                     where `usage` is visible but the client class is SHARED between
                                     the target, judge and reflective roles -- counting calls there
                                     too would double-count what the choke points already counted.

    `calls_with_usage` is reported alongside the token sums on purpose: not every provider returns a
    `usage` block, so token totals are a LOWER BOUND and that coverage must be visible rather than
    silently implied.
    """

    _ROLES = (ROLE_TARGET, ROLE_JUDGE, ROLE_REFLECTIVE, ROLE_UNATTRIBUTED)

    def __init__(self):
        self._lock = threading.RLock()
        self.calls = {r: 0 for r in self._ROLES}
        self.prompt_tokens = {r: 0 for r in self._ROLES}
        self.completion_tokens = {r: 0 for r in self._ROLES}
        self.calls_with_usage = {r: 0 for r in self._ROLES}

    @staticmethod
    def _coerce(prompt_tokens, completion_tokens, total_tokens):
        try:
            pt = int(prompt_tokens or 0)
            ct = int(completion_tokens or 0)
            tt = int(total_tokens or 0)
        except (TypeError, ValueError):
            return 0, 0
        if not ct and tt:
            # Some providers report only a total; attribute the remainder to completion.
            ct = max(0, tt - pt)
        return pt, ct

    def record(self, role: str, prompt_tokens=None, completion_tokens=None, total_tokens=None) -> None:
        """Record one model call, plus token counts when the caller has them."""
        if role not in self.calls:
            role = ROLE_UNATTRIBUTED
        pt, ct = self._coerce(prompt_tokens, completion_tokens, total_tokens)
        with self._lock:
            self.calls[role] += 1
            if pt or ct:
                self.prompt_tokens[role] += pt
                self.completion_tokens[role] += ct
                self.calls_with_usage[role] += 1

    def record_usage(self, role: str, prompt_tokens=None, completion_tokens=None,
                     total_tokens=None) -> None:
        """Add token usage WITHOUT counting a call (client layer; see class docstring)."""
        if role not in self.calls:
            role = ROLE_UNATTRIBUTED
        pt, ct = self._coerce(prompt_tokens, completion_tokens, total_tokens)
        if not (pt or ct):
            return
        with self._lock:
            self.prompt_tokens[role] += pt
            self.completion_tokens[role] += ct
            self.calls_with_usage[role] += 1

    def snapshot(self) -> Dict:
        """Return a JSON-serializable copy of the current tallies."""
        with self._lock:
            out: Dict = {}
            for r in self._ROLES:
                out[r] = {
                    "calls": self.calls[r],
                    "calls_with_usage": self.calls_with_usage[r],
                    "prompt_tokens": self.prompt_tokens[r],
                    "completion_tokens": self.completion_tokens[r],
                    "total_tokens": self.prompt_tokens[r] + self.completion_tokens[r],
                }
            out["totals"] = {
                "calls": sum(self.calls.values()),
                "calls_with_usage": sum(self.calls_with_usage.values()),
                "prompt_tokens": sum(self.prompt_tokens.values()),
                "completion_tokens": sum(self.completion_tokens.values()),
                "total_tokens": sum(self.prompt_tokens.values()) + sum(self.completion_tokens.values()),
            }
            # Tokens are a lower bound unless every call reported usage.
            out["tokens_are_lower_bound"] = out["totals"]["calls_with_usage"] < out["totals"]["calls"]
            return out

    def reset(self) -> None:
        with self._lock:
            for d in (self.calls, self.prompt_tokens, self.completion_tokens, self.calls_with_usage):
                for r in self._ROLES:
                    d[r] = 0


_CALL_ACCOUNTING = CallAccounting()


def call_accounting() -> CallAccounting:
    """Return the process-global call/token accumulator (E0 instrumentation)."""
    return _CALL_ACCOUNTING
