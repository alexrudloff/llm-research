"""EXP-033: Pure-Python Core Logic for the Unified Elastic Local MoE Engine.

Zero MLX/PyTorch dependency so every routing, watchdog, privacy-guard, and pack-budget invariant
is 100% unit-testable in any Python environment:
  1. `TwoStageGhostWatchdog`: Combines Stage-1 Prefill `OOC-Mass` (<10 ms, 0 tokens generated) with
     Stage-2 First-K-Token Decode `OOC-Mass` (catches sibling-language shifts like Python-pack vs
     Rust-code prompts where English algorithm prose looks in-domain during prefill!).
  2. `PrivacySafeHeatmapAggregator`: Implements the security guardrail from Nuriyev & Kulp / Yona et al.
     — NEVER stores per-token expert-ID sequences; accumulates only an order-stripped, time-decayed
     `(L, E)` REAP summary matrix (~24-48 KB) and enforces a minimum-token privacy floor before
     proposing any coarse multi-expert delta pack download.
  3. `compute_roc_auc`: Exact Mann-Whitney U AUROC for evaluating Stage-1 vs Two-Stage watchdog separation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact ROC-AUC (probability a random positive/OOD score exceeds a random negative/ID score)."""
    if not pos_scores or not neg_scores:
        return 0.5
    p = np.asarray(pos_scores, dtype=np.float64)[:, None]
    n = np.asarray(neg_scores, dtype=np.float64)[None, :]
    wins = float(np.sum(p > n)) + 0.5 * float(np.sum(p == n))
    return round(wins / float(len(pos_scores) * len(neg_scores)), 4)


@dataclass
class WatchdogDecision:
    escalate: bool
    stage: str  # "prefill" | "decode_watchdog" | "local"
    prefill_ooc: float
    decode_ooc: float | None
    combined_score: float
    local_tokens_spent: int


class TwoStageGhostWatchdog:
    """Two-stage cloud-escalation sensor using ONLY the 13.4 MB on-device Ghost Router `OOC-Mass`.

    - Stage 1 (Prefill, 0 tokens spent): escalates immediately if `prefill_ooc >= tau_prefill`.
    - Stage 2 (First-K-Token Decode Watchdog, <=K tokens spent): escalates mid-stream if
      `decode_ooc >= tau_decode` (catching sibling-language syntax shifts as soon as code generation begins!).
    """

    def __init__(
        self,
        tau_prefill: float,
        tau_decode: float,
        watchdog_tokens: int = 16,
        combine_alpha: float = 0.5,
    ) -> None:
        self.tau_prefill = float(tau_prefill)
        self.tau_decode = float(tau_decode)
        self.watchdog_tokens = int(watchdog_tokens)
        self.combine_alpha = float(combine_alpha)

    def combine(self, prefill_ooc: float, decode_ooc: float) -> float:
        return float((1.0 - self.combine_alpha) * prefill_ooc + self.combine_alpha * decode_ooc)

    def decide(self, prefill_ooc: float, decode_ooc: float | None = None) -> WatchdogDecision:
        if prefill_ooc >= self.tau_prefill:
            return WatchdogDecision(
                escalate=True,
                stage="prefill",
                prefill_ooc=round(float(prefill_ooc), 4),
                decode_ooc=None,
                combined_score=round(float(prefill_ooc), 4),
                local_tokens_spent=0,
            )
        if decode_ooc is not None:
            comb = self.combine(prefill_ooc, decode_ooc)
            if decode_ooc >= self.tau_decode:
                return WatchdogDecision(
                    escalate=True,
                    stage="decode_watchdog",
                    prefill_ooc=round(float(prefill_ooc), 4),
                    decode_ooc=round(float(decode_ooc), 4),
                    combined_score=round(comb, 4),
                    local_tokens_spent=self.watchdog_tokens,
                )
            return WatchdogDecision(
                escalate=False,
                stage="local",
                prefill_ooc=round(float(prefill_ooc), 4),
                decode_ooc=round(float(decode_ooc), 4),
                combined_score=round(comb, 4),
                local_tokens_spent=self.watchdog_tokens,
            )
        return WatchdogDecision(
            escalate=False,
            stage="local",
            prefill_ooc=round(float(prefill_ooc), 4),
            decode_ooc=None,
            combined_score=round(float(prefill_ooc), 4),
            local_tokens_spent=0,
        )


class PrivacySafeHeatmapAggregator:
    """On-device order-stripped REAP heatmap preventing per-token expert-selection inversion leakage.

    Security invariants (Nuriyev & Kulp; Yona et al.):
      - Never retains token sequences, prompt text, or per-prompt routing lists.
      - Stores ONLY an exponentially-decayed `(L, E)` float32 summary (`48*128*4 = 24.5 KB`).
      - Refuses to emit a delta-pack download manifest until `tokens_accumulated >= min_privacy_tokens`
        and always rounds downloads to coarse multi-expert bundles (`bundle_k >= 8` experts/layer).
    """

    def __init__(
        self,
        num_layers: int = 48,
        num_experts: int = 128,
        decay: float = 0.995,
        min_privacy_tokens: int = 512,
        min_bundle_k: int = 12,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.decay = float(decay)
        self.min_privacy_tokens = int(min_privacy_tokens)
        self.min_bundle_k = int(min_bundle_k)
        self.heatmap = np.zeros((self.num_layers, self.num_experts), dtype=np.float32)
        self.tokens_accumulated = 0

    @property
    def nbytes(self) -> int:
        return int(self.heatmap.nbytes)

    def ingest_batch_summary(self, batch_reap: np.ndarray, n_tokens: int) -> None:
        """Fold an already-summed `(L, E)` batch contribution into the time-decayed aggregate heatmap."""
        arr = np.asarray(batch_reap, dtype=np.float32)
        if arr.shape != (self.num_layers, self.num_experts):
            raise ValueError(f"Expected ({self.num_layers}, {self.num_experts}), got {arr.shape}")
        if n_tokens <= 0:
            return
        self.heatmap *= np.float32(self.decay)
        self.heatmap += arr
        self.tokens_accumulated += int(n_tokens)

    def propose_coarse_delta_bundle(
        self,
        current_kept: list[np.ndarray],
        add_k: int = 12,
    ) -> list[np.ndarray] | None:
        """Return a coarse `+add_k` experts/layer expansion bundle ONLY once privacy token floor is met."""
        if self.tokens_accumulated < self.min_privacy_tokens:
            return None
        k_req = max(int(add_k), self.min_bundle_k)
        bundle: list[np.ndarray] = []
        for li in range(self.num_layers):
            cur_set = set(int(x) for x in current_kept[li].tolist())
            order = np.argsort(-self.heatmap[li], kind="mergesort")
            missing = [int(e) for e in order if int(e) not in cur_set][:k_req]
            bundle.append(np.array(missing, dtype=np.int32))
        return bundle


def calibrate_watchdog_thresholds(
    id_prefill: list[float],
    id_decode: list[float],
    fpr_budget: float = 0.05,
) -> tuple[float, float]:
    """Calibrate `(tau_prefill, tau_decode)` strictly from in-domain calibration traffic at target FPR."""
    q = float(min(max(1.0 - fpr_budget, 0.5), 0.999))
    tau_p = float(np.quantile(np.asarray(id_prefill, dtype=np.float64), q)) + 1e-4
    tau_d = float(np.quantile(np.asarray(id_decode, dtype=np.float64), q)) + 1e-4
    return round(tau_p, 4), round(tau_d, 4)
