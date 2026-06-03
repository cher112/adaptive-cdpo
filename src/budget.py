"""Budget tracker + hard cost-gate for the TMI experiment matrix.

Tinker pricing is opaque (no rates in code), so the workflow is:
  1. record token counts for every run (always available from train metrics),
  2. read the ACTUAL $ from the Tinker/Modal dashboards after a gate and store it,
  3. once one gate is priced, derive ``rate_usd_per_1k_tokens`` to *estimate* later gates,
  4. ``gate_check`` refuses to proceed when ``spent + estimate`` would exceed the cap.

State is an immutable ``BudgetState`` persisted to JSON (``data/budget.json`` locally,
``/results/budget.json`` inside Modal). All mutators return a new state — no in-place edits.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace

HARD_CAP_USD: float = 150.0


class BudgetExceeded(Exception):
    """Raised by ``gate_check`` when a planned spend would exceed the hard cap."""


@dataclass(frozen=True)
class BudgetEntry:
    """One recorded unit of spend (a run, an eval batch, ...)."""

    gate: str
    label: str
    tokens: int = 0
    est_usd: float = 0.0
    actual_usd: float | None = None  # filled in from the dashboard after the fact
    note: str = ""

    def effective_usd(self) -> float:
        """Actual cost if known, else the estimate (conservative for gate checks)."""
        return self.actual_usd if self.actual_usd is not None else self.est_usd


@dataclass(frozen=True)
class BudgetState:
    cap_usd: float = HARD_CAP_USD
    rate_usd_per_1k_tokens: float | None = None  # calibrated after Gate-0
    entries: tuple[BudgetEntry, ...] = ()

    # --- queries -----------------------------------------------------------
    def spent_usd(self) -> float:
        return sum(e.effective_usd() for e in self.entries)

    def remaining_usd(self) -> float:
        return self.cap_usd - self.spent_usd()

    def total_tokens(self) -> int:
        return sum(e.tokens for e in self.entries)

    def can_afford(self, est_usd: float) -> bool:
        return self.spent_usd() + est_usd <= self.cap_usd + 1e-9

    def estimate_usd(self, tokens: int) -> float | None:
        """$ estimate for ``tokens`` using the calibrated rate, or None if uncalibrated."""
        if self.rate_usd_per_1k_tokens is None:
            return None
        return self.rate_usd_per_1k_tokens * tokens / 1000.0

    # --- immutable mutators ------------------------------------------------
    def with_entry(self, entry: BudgetEntry) -> "BudgetState":
        return replace(self, entries=self.entries + (entry,))

    def with_rate(self, rate_usd_per_1k_tokens: float) -> "BudgetState":
        return replace(self, rate_usd_per_1k_tokens=rate_usd_per_1k_tokens)

    def summary(self) -> str:
        rate = (
            f"{self.rate_usd_per_1k_tokens:.5f}"
            if self.rate_usd_per_1k_tokens is not None
            else "uncalibrated"
        )
        return (
            f"budget: spent ${self.spent_usd():.2f} / cap ${self.cap_usd:.2f} "
            f"(remaining ${self.remaining_usd():.2f}); {len(self.entries)} entries; "
            f"{self.total_tokens()} tokens; rate $/1k={rate}"
        )


def gate_check(state: BudgetState, est_usd: float, label: str) -> None:
    """Raise ``BudgetExceeded`` if committing ``est_usd`` would breach the cap."""
    if not state.can_afford(est_usd):
        raise BudgetExceeded(
            f"{label}: spent ${state.spent_usd():.2f} + planned ${est_usd:.2f} "
            f"> cap ${state.cap_usd:.2f} (remaining ${state.remaining_usd():.2f})"
        )


# --- persistence ----------------------------------------------------------
def load(path: str, cap_usd: float = HARD_CAP_USD) -> BudgetState:
    """Load state from JSON, or return a fresh capped state if the file is absent."""
    if not os.path.exists(path):
        return BudgetState(cap_usd=cap_usd)
    with open(path) as f:
        raw = json.load(f)
    entries = tuple(BudgetEntry(**e) for e in raw.get("entries", []))
    return BudgetState(
        cap_usd=raw.get("cap_usd", cap_usd),
        rate_usd_per_1k_tokens=raw.get("rate_usd_per_1k_tokens"),
        entries=entries,
    )


def save(path: str, state: BudgetState) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "cap_usd": state.cap_usd,
        "rate_usd_per_1k_tokens": state.rate_usd_per_1k_tokens,
        "spent_usd": round(state.spent_usd(), 4),
        "remaining_usd": round(state.remaining_usd(), 4),
        "entries": [asdict(e) for e in state.entries],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
