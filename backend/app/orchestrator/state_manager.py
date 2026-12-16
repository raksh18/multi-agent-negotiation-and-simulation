import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4


class StateManager:
    """Process-local session store with per-session mutation locks.

    Replace this store with a persistent implementation when sessions must survive
    restarts or be shared across worker processes.
    """

    def __init__(self):
        self.negotiations: dict[str, dict] = {}
        self._registry_lock = RLock()
        self._session_locks: dict[str, RLock] = {}
        self._change_watchers_lock = RLock()
        self._change_watchers: dict[str, dict[asyncio.Event, asyncio.AbstractEventLoop]] = {}

    def create_negotiation(
        self,
        scenario: str,
        mode: str,
        agents: list[dict],
        max_rounds: int = 10,
        **metadata,
    ) -> dict:
        negotiation_id = str(uuid4())
        normalized_agents = []
        for index, agent in enumerate(agents):
            participant = dict(agent)
            participant.setdefault("id", f"agent-{index + 1}")
            participant.setdefault("type", "ai")
            participant["is_human"] = participant["type"] == "human"
            normalized_agents.append(participant)

        state = {
            "negotiation_id": negotiation_id,
            "scenario": scenario,
            "mode": mode,
            "agents": normalized_agents,
            "current_round": 1,
            "max_rounds": max_rounds,
            "current_turn": 0,
            "status": "active",
            "current_offer": None,
            "current_offer_agent_id": None,
            "history": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
            "action_revision": 0,
        }
        with self._registry_lock:
            self.negotiations[negotiation_id] = state
            self._session_locks[negotiation_id] = RLock()
        return state

    def get_negotiation(self, negotiation_id: str):
        return self.negotiations.get(negotiation_id)

    def snapshot(self, negotiation_id: str):
        with self.mutation_lock(negotiation_id):
            state = self.get_negotiation(negotiation_id)
            return deepcopy(state) if state is not None else None

    def snapshot_with_current_agent(
        self,
        negotiation_id: str,
        change_event: asyncio.Event | None = None,
    ):
        with self.mutation_lock(negotiation_id):
            if change_event is not None:
                change_event.clear()
            state = self.get_negotiation(negotiation_id)
            if state is None:
                return None

            snapshot = deepcopy(state)
            current_agent = None
            agents = snapshot["agents"]
            index = snapshot["current_turn"]
            if (
                snapshot["status"] == "active"
                and agents
                and 0 <= index < len(agents)
            ):
                current_agent = agents[index]

            return snapshot, current_agent, snapshot["action_revision"]

    def subscribe_to_changes(self, negotiation_id: str) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._change_watchers_lock:
            self._change_watchers.setdefault(negotiation_id, {})[event] = loop
        return event

    def unsubscribe_from_changes(
        self,
        negotiation_id: str,
        event: asyncio.Event,
    ) -> None:
        with self._change_watchers_lock:
            watchers = self._change_watchers.get(negotiation_id)
            if watchers is None:
                return
            watchers.pop(event, None)
            if not watchers:
                self._change_watchers.pop(negotiation_id, None)

    def notify_state_changed(self, negotiation_id: str) -> None:
        with self._change_watchers_lock:
            watchers = tuple(
                self._change_watchers.get(negotiation_id, {}).items()
            )

        for event, loop in watchers:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                self.unsubscribe_from_changes(negotiation_id, event)

    def mutation_lock(self, negotiation_id: str):
        with self._registry_lock:
            lock = self._session_locks.get(negotiation_id)
        if lock is None:
            from contextlib import nullcontext
            return nullcontext()
        return lock
