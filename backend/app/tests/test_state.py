import asyncio
from threading import Event, Thread, current_thread

from app.orchestrator import state_manager as state_manager_module
from app.orchestrator.state_manager import StateManager
from app.routers import websocket


def test_create_negotiation_assigns_identity_and_process_local_state():
    manager = StateManager()
    state = manager.create_negotiation(
        "test-scenario",
        "sim",
        [{"id": "buyer", "name": "Buyer"}, {"id": "vendor", "name": "Vendor"}],
        max_rounds=4,
        scenario_id="test-scenario",
    )
    assert state["negotiation_id"]
    assert manager.get_negotiation(state["negotiation_id"]) is state
    assert state["status"] == "active"
    assert state["current_round"] == 1
    assert state["current_turn"] == 0


def test_snapshot_isolated_and_mutation_lock_is_session_specific():
    manager = StateManager()
    state = manager.create_negotiation("test", "sim", [{"id": "a"}, {"id": "b"}])
    snapshot = manager.snapshot(state["negotiation_id"])
    snapshot["agents"][0]["name"] = "Changed copy"
    assert manager.get_negotiation(state["negotiation_id"])["agents"][0].get("name") is None
    with manager.mutation_lock(state["negotiation_id"]):
        manager.get_negotiation(state["negotiation_id"])["current_round"] = 2
    assert manager.snapshot(state["negotiation_id"])["current_round"] == 2


def test_snapshot_with_current_agent_serializes_with_concurrent_mutation(monkeypatch):
    manager = StateManager()
    state = manager.create_negotiation(
        "test",
        "simulation",
        [{"id": "a"}, {"id": "b"}],
    )
    negotiation_id = state["negotiation_id"]
    snapshot_copied = Event()
    release_snapshot = Event()
    writer_lock_attempted = Event()
    mutation_finished = Event()
    original_deepcopy = state_manager_module.deepcopy
    original_mutation_lock = manager.mutation_lock
    result = []

    def pause_after_copy(value):
        copied = original_deepcopy(value)
        if value is state:
            snapshot_copied.set()
            assert release_snapshot.wait(timeout=5)
        return copied

    class ObservedLock:
        def __init__(self, lock):
            self.lock = lock

        def __enter__(self):
            writer_lock_attempted.set()
            self.lock.acquire()

        def __exit__(self, exc_type, exc_value, traceback):
            self.lock.release()

    def observed_mutation_lock(session_id):
        lock = original_mutation_lock(session_id)
        if current_thread().name == "concurrent-writer":
            return ObservedLock(lock)
        return lock

    monkeypatch.setattr(state_manager_module, "deepcopy", pause_after_copy)
    monkeypatch.setattr(manager, "mutation_lock", observed_mutation_lock)

    snapshot_thread = Thread(
        target=lambda: result.append(
            manager.snapshot_with_current_agent(negotiation_id)
        ),
        name="snapshot-reader",
    )
    snapshot_thread.start()
    try:
        assert snapshot_copied.wait(timeout=5)

        def mutate_state():
            with manager.mutation_lock(negotiation_id):
                state["current_turn"] = 1
                state["action_revision"] = 1
                mutation_finished.set()

        writer_thread = Thread(
            target=mutate_state,
            name="concurrent-writer",
        )
        writer_thread.start()
        assert writer_lock_attempted.wait(timeout=5)
        assert not mutation_finished.is_set()

        release_snapshot.set()
        snapshot_thread.join(timeout=5)
        writer_thread.join(timeout=5)
        assert not snapshot_thread.is_alive()
        assert not writer_thread.is_alive()
    finally:
        release_snapshot.set()
        snapshot_thread.join(timeout=5)

    snapshot, current_agent, action_revision = result[0]
    assert snapshot["current_turn"] == 0
    assert current_agent["id"] == "a"
    assert action_revision == snapshot["action_revision"] == 0
    assert state["current_turn"] == state["action_revision"] == 1


def test_controller_waiters_and_cleanup_preserve_single_ownership():
    async def run():
        websocket._session_drivers.clear()
        websocket._session_driver_waiters.clear()
        session_id = "controller-lifecycle-test"
        first = websocket._driver_lock(session_id)
        await first.acquire()
        assert first.locked()

        second = websocket._driver_lock(session_id)
        assert second is first
        second_waiter = asyncio.create_task(second.acquire())
        await asyncio.sleep(0)
        assert not second_waiter.done()

        first.release()
        websocket._release_driver_lock(session_id)
        await asyncio.wait_for(second_waiter, timeout=1)
        second.release()
        websocket._release_driver_lock(session_id)

        assert session_id not in websocket._session_drivers
        assert session_id not in websocket._session_driver_waiters

    asyncio.run(run())


def test_state_change_subscription_is_removed():
    async def run():
        manager = StateManager()
        state = manager.create_negotiation(
            "test",
            "simulation",
            [{"id": "a"}, {"id": "b"}],
        )
        event = manager.subscribe_to_changes(state["negotiation_id"])
        assert event in manager._change_watchers[state["negotiation_id"]]
        manager.unsubscribe_from_changes(state["negotiation_id"], event)
        assert state["negotiation_id"] not in manager._change_watchers

    asyncio.run(run())
