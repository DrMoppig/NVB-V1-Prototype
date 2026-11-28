"""Lokale Erfolgs- und Fehlschlagsspuren fuer NVB-Loesungswege."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .brain import NVBBrain
from .model import clamp

if TYPE_CHECKING:
    from .paging import NeuralPageStore


SUCCESS_ID = "outcome:success"
FAILURE_ID = "outcome:failure"


def ensure_outcome_neurons(brain: NVBBrain) -> None:
    if SUCCESS_ID not in brain.neurons:
        brain.add_neuron(SUCCESS_ID, labels={"outcome", "success"}, memory_capacity=96)
    if FAILURE_ID not in brain.neurons:
        brain.add_neuron(FAILURE_ID, labels={"outcome", "failure"}, memory_capacity=96)


def path_reliability(brain: NVBBrain, node_id: str) -> float:
    """0.5 ist unbewertet; lokale Erfahrung verschiebt den Wert."""

    success = brain.connections.get((node_id, SUCCESS_ID))
    failure = brain.connections.get((node_id, FAILURE_ID))
    positive = (
        success.utility + abs(success.weight) if success is not None else 0.0
    )
    negative = (
        failure.utility + abs(failure.weight) if failure is not None else 0.0
    )
    return (positive + 1.0) / (positive + negative + 2.0)


class SolutionEvaluator:
    """Bewertet einen einzelnen aktiven Pfad ohne globalen Loss."""

    def __init__(
        self,
        brain: NVBBrain,
        page_store: "NeuralPageStore | None" = None,
    ) -> None:
        self.brain = brain
        self.page_store = page_store
        ensure_outcome_neurons(brain)

    def record_path(self, node_id: str, successful: bool) -> float:
        if node_id not in self.brain.neurons:
            raise KeyError(f"Lösungspfad ist nicht aktiv: {node_id}")
        outcome_id = SUCCESS_ID if successful else FAILURE_ID
        key = (node_id, outcome_id)
        if key not in self.brain.connections:
            self.brain.connect(
                node_id,
                outcome_id,
                weight=0.02,
                delay=1,
                learning_rate=0.014,
            )
        connection = self.brain.connections[key]
        connection.utility = min(8.0, connection.utility + 0.35)
        connection.weight = clamp(connection.weight + 0.08, 0.0, 3.0)
        self.brain.step({node_id: 0.8, outcome_id: 1.0})
        self.brain.step()
        return path_reliability(self.brain, node_id)

    def record_episode(self, unit_id: int, successful: bool) -> float:
        if self.page_store is None:
            raise ValueError("Fuer eine ausgelagerte Episode fehlt der Seitenspeicher")
        from .reasoning import task_neuron_id

        node_id = self.page_store.load_episode(self.brain, unit_id)
        try:
            return self.record_path(node_id, successful)
        finally:
            self.page_store.save_and_evict(self.brain, unit_id)
