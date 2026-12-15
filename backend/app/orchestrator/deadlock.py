"""Deadlock detection and resolution (Milestone 3, module 5).

Deterministic, no LLM. It runs each time a round CLOSES (every agent has acted) and asks:
is the gap between the agents' latest offers still closing?

    ok -> warning -> deadlock (mediator suggestion) -> resolved | negotiation ended

* warning   one round before the stall limit
* deadlock  N rounds without progress: a mediator suggestion (the average of the agents' latest
            offers) is recorded, sent to the browser and passed to the agents in their context
* resolved  progress resumed after the suggestion
* ended     the agents ignored the suggestion for `mediation_grace_rounds` rounds: the negotiation is
            finished with status 'deadlock' and a clear termination_reason (the existing websocket code
            then sends the deadlock + finished events, and the report picks the reason up)

All state lives in state["deadlock"], so it follows the session like everything else in StateManager.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace
from typing import Any

OFFER_ACTIONS = {"offer", "counteroffer", "counter"}


@dataclass(frozen=True)
class DeadlockConfig:
    enabled: bool = True
    stall_rounds: int = 3             # N: closed rounds without progress before mediation
    min_closure_pct: float = 5.0      # progress = the gap shrank by at least this % of itself
    min_movement_pct: float = 1.0     # fallback when no gap exists: someone moved by this much
    converged_pct: float = 0.5        # offers this close count as agreed; never a deadlock
    mediation_grace_rounds: int = 2   # rounds the agents get to react to the suggestion
    max_mediations: int = 1           # mediation attempts before the negotiation is ended

    @classmethod
    def from_env(cls) -> "DeadlockConfig":
        def num(name: str, default, cast):
            try:
                return cast(os.getenv(name, default))
            except (TypeError, ValueError):
                return default
        return cls(
            enabled=os.getenv("DEADLOCK_ENABLED", "1").strip().lower() not in {"0", "false", "no"},
            stall_rounds=max(2, num("DEADLOCK_STALL_ROUNDS", 3, int)),
            min_closure_pct=num("DEADLOCK_MIN_CLOSURE_PCT", 5.0, float),
            mediation_grace_rounds=max(1, num("DEADLOCK_GRACE_ROUNDS", 2, int)),
            max_mediations=max(0, num("DEADLOCK_MAX_MEDIATIONS", 1, int)),
        )

    def for_state(self, state: dict) -> "DeadlockConfig":
        """A session may carry its own overrides in state['deadlock_config']."""
        override = state.get("deadlock_config")
        if not isinstance(override, dict):
            return self
        allowed = {f.name for f in fields(self)}
        try:
            return replace(self, **{k: v for k, v in override.items() if k in allowed})
        except TypeError:
            return self

    def stall_limit(self, max_rounds: int) -> int:
        """N, scaled down for short negotiations so the rule can still fire before the round limit."""
        return max(2, min(self.stall_rounds, max_rounds // 2))


#reading history

def _numeric_terms(offer: Any) -> dict[str, float]:
    terms: dict[str, float] = {}
    if isinstance(offer, dict):
        for key, value in offer.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                continue                      # text terms and bad values are ignored
            terms[str(key)] = float(value)
    return terms


@dataclass
class _Offer:
    round: int
    agent_id: str
    terms: dict[str, float]


def extract_offers(history: list[Any], upto_round: int) -> list[_Offer]:
    offers: list[_Offer] = []
    for event in history or []:
        if not isinstance(event, dict) or event.get("action") not in OFFER_ACTIONS:
            continue
        terms = _numeric_terms(event.get("offer"))
        agent_id = event.get("agent_id") or event.get("agent")
        rnd = event.get("round")
        if terms and agent_id and isinstance(rnd, int) and 0 < rnd <= upto_round:
            offers.append(_Offer(rnd, str(agent_id), terms))
    return offers


#measuring

def relative_distance(a: dict[str, float], b: dict[str, float]) -> float | None:
    """Average relative difference, in %, over the numeric terms two offers share."""
    shared = set(a) & set(b)
    if not shared:
        return None
    diffs = [abs(a[k] - b[k]) / max(abs(a[k]), abs(b[k]), 1e-9) for k in shared]
    return 100.0 * sum(diffs) / len(diffs)


def _mean_pairwise_gap(latest: dict[str, dict[str, float]]) -> float | None:
    agents = list(latest)
    gaps = [
        d for i in range(len(agents)) for j in range(i + 1, len(agents))
        if (d := relative_distance(latest[agents[i]], latest[agents[j]])) is not None
    ]
    return sum(gaps) / len(gaps) if gaps else None


def compromise_offer(latest: dict[str, dict[str, float]]) -> dict[str, float] | None:
    """Meet in the middle. For splits where every offer adds up to the same total (a budget),
    the average adds up to that total too."""
    if len(latest) < 2:
        return None
    result: dict[str, float] = {}
    for term in sorted({t for offer in latest.values() for t in offer}):
        values = [offer[term] for offer in latest.values() if term in offer]
        result[term] = round(sum(values) / len(values), 2)
    return result


@dataclass
class _RoundStats:
    round: int
    gap: float | None
    progress: bool


def compute_round_stats(offers: list[_Offer], cfg: DeadlockConfig):
    """Per closed round: how far apart the agents are, and did the gap close.
    Returns (stats, each agent's latest offer)."""
    by_round: dict[int, list[_Offer]] = {}
    for offer in offers:
        by_round.setdefault(offer.round, []).append(offer)

    latest: dict[str, dict[str, float]] = {}
    stats: list[_RoundStats] = []
    prev_gap: float | None = None
    for rnd in sorted(by_round):
        movement: float | None = None
        new_agent = False
        for offer in by_round[rnd]:
            before = latest.get(offer.agent_id)
            if before is None:
                new_agent = True              # an agent entering the negotiation counts as progress
            else:
                d = relative_distance(before, offer.terms)
                if d is not None:
                    movement = d if movement is None else max(movement, d)
            latest[offer.agent_id] = offer.terms
        gap = _mean_pairwise_gap(latest)

        if not stats or new_agent:
            progress = True                   # nothing to compare against yet
        elif gap is not None and prev_gap is not None:
            if prev_gap <= cfg.converged_pct:
                progress = True               # already essentially agreed
            else:
                progress = (prev_gap - gap) / prev_gap * 100.0 >= cfg.min_closure_pct
        else:
            progress = movement is not None and movement >= cfg.min_movement_pct
        stats.append(_RoundStats(rnd, gap, progress))
        if gap is not None:
            prev_gap = gap
    return stats, latest


def trailing_stalled(stats: list[_RoundStats]) -> int:
    count = 0
    for s in reversed(stats):
        if s.progress:
            break
        count += 1
    return count


def _fmt(offer: dict[str, float]) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {f'{v:,.2f}'.rstrip('0').rstrip('.')}" for k, v in offer.items())


# manager

def _new_record() -> dict[str, Any]:
    return {"stage": "ok", "stalled_rounds": 0, "gap_pct": None, "mediation_round": None,
            "mediations_used": 0, "suggested_offer": None, "notices": []}


class DeadlockManager:
    def __init__(self, config: DeadlockConfig | None = None):
        self.config = config or DeadlockConfig.from_env()

    def on_round_closed(self, state: dict, closed_round: int, event: dict | None = None) -> list[dict]:
        """Call once per closed round, from inside the session lock. Returns the new notices.
        May end the negotiation by setting state['status'] = 'deadlock'."""
        cfg = self.config.for_state(state)
        if not cfg.enabled or state.get("status") != "active":
            return []

        dl = state.setdefault("deadlock", _new_record())
        stats, latest = compute_round_stats(extract_offers(state.get("history", []), closed_round), cfg)
        if not stats:
            return []

        last = stats[-1]
        stalled = trailing_stalled(stats)
        limit = cfg.stall_limit(int(state.get("max_rounds") or 10))
        dl["stalled_rounds"] = stalled
        dl["gap_pct"] = None if last.gap is None else round(last.gap, 2)
        mediating = dl["mediation_round"] is not None
        notices: list[dict] = []

        def notice(stage: str, text: str, suggestion: dict | None = None) -> None:
            n = {"type": "deadlock", "stage": stage, "message": text, "round": closed_round,
                 "stalled_rounds": stalled, "gap_pct": dl["gap_pct"], "suggested_offer": suggestion,
                 "event_timestamp": (event or {}).get("timestamp")}
            dl["notices"].append(n)
            notices.append(n)

        # Offers have (almost) met: never a deadlock.
        if last.gap is not None and last.gap <= cfg.converged_pct:
            if mediating:
                dl["mediation_round"] = None
                notice("resolved", "The offers have come together after mediation.")
            dl["stage"] = "ok"
            return notices

        if not mediating:
            if stalled >= limit:
                if dl["mediations_used"] >= cfg.max_mediations:
                    self._end(state, dl, f"Deadlock: no progress for {stalled} rounds and no mediation attempts remain.")
                    return notices
                suggestion = compromise_offer(latest)
                dl.update(mediation_round=closed_round, mediations_used=dl["mediations_used"] + 1,
                          suggested_offer=suggestion, stage="deadlock")
                gap_text = f" (offers are still {last.gap:.1f}% apart)" if last.gap is not None else ""
                notice("deadlock",
                       f"Deadlock detected: no progress for {stalled} rounds{gap_text}. "
                       + (f"A mediator suggests meeting in the middle: {_fmt(suggestion)}. " if suggestion else "")
                       + f"The agents have {cfg.mediation_grace_rounds} rounds to respond.", suggestion)
            elif stalled >= 1 and stalled == limit - 1:
                if dl["stage"] != "warning":
                    notice("warning", f"The negotiation is slowing down: no meaningful movement for {stalled} "
                                      f"round(s). Mediation starts after {limit} stalled rounds.")
                dl["stage"] = "warning"
            else:
                dl["stage"] = "ok"
            return notices

        # A mediator suggestion is active: did the agents react?
        med_round = dl["mediation_round"]
        if any(s.progress for s in stats if s.round > med_round):
            dl["mediation_round"] = None
            dl["stage"] = "ok"
            notice("resolved", "Progress resumed after mediation.")
        elif closed_round - med_round >= cfg.mediation_grace_rounds:
            self._end(state, dl, f"Deadlock: no progress for {stalled} rounds and the mediator's "
                                 "suggestion was not taken up.")
        return notices

    @staticmethod
    def _end(state: dict, dl: dict, reason: str) -> None:
        # The existing websocket code (_terminal_events) turns this into the 'deadlock' and 'finished' events.
        state["status"] = "deadlock"
        state["termination_reason"] = reason
        dl["stage"] = "ended"


def deadlock_context(state: dict) -> dict[str, Any] | None:
    """What the AI agents get in their context while a warning or mediation is active."""
    dl = state.get("deadlock")
    if not dl or dl.get("stage") not in {"warning", "deadlock"}:
        return None
    return {"stage": dl["stage"], "stalled_rounds": dl["stalled_rounds"], "gap_pct": dl["gap_pct"],
            "mediator_suggestion": dl.get("suggested_offer") if dl["stage"] == "deadlock" else None}