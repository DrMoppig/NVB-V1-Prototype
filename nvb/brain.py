"""Kontinuierliche Laufzeit für den dynamischen NVB-Graphen."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .model import Connection, Dynamics, VirtualNeuron, clamp


@dataclass(slots=True)
class BrainConfig:
    seed: int = 7
    structural_interval: int = 25
    growth_threshold: float = 0.055
    growth_score_decay: float = 0.96
    max_connections_per_neuron: int = 8
    prune_min_age: int = 180
    prune_utility: float = 0.0008
    neurogenesis_threshold: float = 0.82
    neurogenesis_cooldown: int = 300
    max_neurons: int = 128
    enable_neurogenesis: bool = True


@dataclass(slots=True)
class StepReport:
    tick: int
    outputs: dict[str, float]
    mean_abs_surprise: float
    changed_weights: int
    grown_connections: tuple[tuple[str, str], ...] = ()
    pruned_connections: tuple[tuple[str, str], ...] = ()
    born_neurons: tuple[str, ...] = ()


class NVBBrain:
    """Ein Graph autonomer Neuronen mit ereignisbasiertem Signaltransport."""

    # Eigene NVB-Regulationsprinzipien. Die Werte sind Teil der Laufzeitregel,
    # nicht eines klassischen Layer- oder Optimierungsverfahrens.
    ASSOCIATIVE_IMPULSE_BUDGET = 1.4
    TEMPORAL_IMPULSE_BUDGET = 1.2
    PLASTIC_WEIGHT_BASE_BUDGET = 1.5
    PLASTIC_WEIGHT_ROOT_BONUS = 0.25
    GROUNDING_WEIGHT_BASE_BUDGET = 1.2
    GROUNDING_WEIGHT_ROOT_BONUS = 0.20

    def __init__(self, config: BrainConfig | None = None) -> None:
        self.config = config or BrainConfig()
        self.tick = 0
        self.neurons: dict[str, VirtualNeuron] = {}
        self.connections: dict[tuple[str, str], Connection] = {}
        self._events: list[tuple[int, int, str, str, float]] = []
        self._focused_event_sequences: set[int] = set()
        self._event_sequence = 0
        self._growth_scores: dict[tuple[str, str], float] = {}
        self._rng = random.Random(self.config.seed)
        self._birth_sequence = 0
        self._last_birth_tick = -self.config.neurogenesis_cooldown

    def add_neuron(
        self,
        neuron_id: str,
        *,
        dynamics: Dynamics | None = None,
        labels: Iterable[str] = (),
        memory_capacity: int = 96,
    ) -> VirtualNeuron:
        if neuron_id in self.neurons:
            raise ValueError(f"Neuron existiert bereits: {neuron_id}")
        neuron = VirtualNeuron(
            neuron_id=neuron_id,
            dynamics=dynamics or self._varied_dynamics(),
            labels=set(labels),
            memory_capacity=memory_capacity,
        )
        self.neurons[neuron_id] = neuron
        return neuron

    def remove_neuron(self, neuron_id: str) -> None:
        if neuron_id not in self.neurons:
            raise KeyError(neuron_id)
        del self.neurons[neuron_id]
        for key in [key for key in self.connections if neuron_id in key]:
            del self.connections[key]
        self._events = [event for event in self._events if neuron_id not in event[2:4]]
        heapq.heapify(self._events)
        remaining_sequences = {event[1] for event in self._events}
        self._focused_event_sequences.intersection_update(remaining_sequences)
        self._growth_scores = {
            key: score
            for key, score in self._growth_scores.items()
            if neuron_id not in key
        }

    def connect(
        self,
        source: str,
        target: str,
        *,
        weight: float | None = None,
        delay: int = 1,
        learning_rate: float = 0.012,
        frozen: bool = False,
    ) -> Connection:
        if source == target:
            raise ValueError("Selbstverbindungen werden im ersten Prototyp nicht verwendet")
        if source not in self.neurons or target not in self.neurons:
            raise KeyError("Quelle und Ziel müssen existierende Neuronen sein")
        if delay < 1:
            raise ValueError("Die Verzögerung muss mindestens einen Tick betragen")
        key = (source, target)
        if key in self.connections:
            raise ValueError(f"Verbindung existiert bereits: {source} -> {target}")
        connection = Connection(
            source=source,
            target=target,
            weight=clamp(
                self._rng.uniform(-0.18, 0.18) if weight is None else weight,
                -3.0,
                3.0,
            ),
            delay=delay,
            learning_rate=learning_rate,
            frozen=frozen,
        )
        self.connections[key] = connection
        return connection

    def disconnect(self, source: str, target: str) -> Connection:
        return self.connections.pop((source, target))

    def step(self, external: dict[str, float] | None = None) -> StepReport:
        """Verarbeitet genau einen diskreten Zeitschritt.

        Externe Werte sind keine Sonderneuronen, sondern Umweltsignale. Alle
        Graphsignale treffen wegen ihrer Verzögerung erst in späteren Ticks ein;
        dadurch hängt das Ergebnis nicht von der Iterationsreihenfolge ab.
        """

        external = external or {}
        unknown = set(external) - self.neurons.keys()
        if unknown:
            raise KeyError(f"Unbekannte Zielneuronen: {sorted(unknown)}")

        received = {neuron_id: 0.0 for neuron_id in self.neurons}
        temporal_focus = {neuron_id: 0.0 for neuron_id in self.neurons}
        focus_nodes = set(external)
        while self._events and self._events[0][0] <= self.tick:
            _, event_sequence, source, target, value = heapq.heappop(self._events)
            carried_focus = event_sequence in self._focused_event_sequences
            self._focused_event_sequences.discard(event_sequence)
            if source in self.neurons and target in self.neurons:
                received[target] += value
                if (
                    carried_focus
                    and "sequence" in self.neurons[source].labels
                    and "word" in self.neurons[target].labels
                ):
                    temporal_focus[target] += value
                if carried_focus:
                    focus_nodes.add(target)
        for neuron_id, value in external.items():
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"Nicht-endliches Umweltsignal für {neuron_id}")
            received[neuron_id] += numeric_value

        previous_outputs = {
            neuron_id: neuron.state.output
            for neuron_id, neuron in self.neurons.items()
        }
        for neuron_id in sorted(self.neurons):
            self.neurons[neuron_id].integrate(received[neuron_id], self.tick)

        self._apply_change_contest(
            previous_outputs, temporal_focus, set(external)
        )
        self._schedule_bounded_signals(focus_nodes)

        changed_weights = 0
        for connection in self.connections.values():
            source = self.neurons[connection.source]
            target = self.neurons[connection.target]
            delta = connection.adapt(source.state.trace, target.state.surprise)
            changed_weights += int(abs(delta) > 1e-12)
        self.rebalance_plastic_weights()

        # Ohne Strukturintervalle werden die Kandidaten niemals ausgewertet.
        # Das Ueberspringen verhindert in grossen Erfahrungsgraphen eine
        # nutzlose quadratische Paarpruefung pro Umweltschritt.
        if self.config.structural_interval > 0:
            self._observe_growth_candidates()
        grown: tuple[tuple[str, str], ...] = ()
        pruned: tuple[tuple[str, str], ...] = ()
        born: tuple[str, ...] = ()
        if self.config.structural_interval > 0 and (self.tick + 1) % self.config.structural_interval == 0:
            grown, pruned, born = self._structural_update()

        outputs = {
            neuron_id: neuron.state.output
            for neuron_id, neuron in self.neurons.items()
        }
        mean_surprise = (
            sum(abs(neuron.state.surprise) for neuron in self.neurons.values())
            / len(self.neurons)
            if self.neurons
            else 0.0
        )
        report = StepReport(
            tick=self.tick,
            outputs=outputs,
            mean_abs_surprise=mean_surprise,
            changed_weights=changed_weights,
            grown_connections=grown,
            pruned_connections=pruned,
            born_neurons=born,
        )
        self.tick += 1
        return report

    def rebalance_plastic_weights(self) -> int:
        """Begrenzt lokale plastische Ausgangsmasse ohne globale Normierung.

        Jeder Quellknoten besitzt einen eigenen Gewichtsraum, der nur mit der
        Quadratwurzel seiner plastischen Kontaktzahl wächst. Stabile Zeitfäden
        haben einen getrennten Impulshaushalt und werden hier nicht verändert.
        """

        outgoing: dict[tuple[str, str], list[Connection]] = {}
        for connection in self.connections.values():
            if not connection.frozen:
                space = (
                    "grounding"
                    if self._is_reciprocal_grounding(connection)
                    else "association"
                )
                outgoing.setdefault((connection.source, space), []).append(connection)
        changed = 0
        for (_, space), connections in outgoing.items():
            total = sum(abs(connection.weight) for connection in connections)
            if space == "grounding":
                budget = (
                    self.GROUNDING_WEIGHT_BASE_BUDGET
                    + self.GROUNDING_WEIGHT_ROOT_BONUS
                    * math.sqrt(len(connections))
                )
            else:
                budget = (
                    self.PLASTIC_WEIGHT_BASE_BUDGET
                    + self.PLASTIC_WEIGHT_ROOT_BONUS
                    * math.sqrt(len(connections))
                )
            if total <= budget or total == 0.0:
                continue
            scale = budget / total
            for connection in connections:
                connection.weight *= scale
                changed += 1
        return changed

    def discard_pending_signals(self) -> int:
        """Verwirft Signale eines inkompatiblen früheren Laufzeitregimes."""

        count = len(self._events)
        self._events.clear()
        self._focused_event_sequences.clear()
        return count

    def enter_quiet_state(self) -> int:
        """Beendet alte Impulswellen, ohne Langzeitlernen zu löschen.

        Lokale Vorhersagen, Gewichte, Gedächtnisrahmen, Alter und
        Strukturspuren bleiben erhalten. Nur momentan kreisende Signale und
        kurzlebige elektrische Größen werden zurückgesetzt.
        """

        discarded = self.discard_pending_signals()
        for neuron in self.neurons.values():
            state = neuron.state
            state.potential = 0.0
            state.activation = 0.0
            state.output = 0.0
            state.surprise = 0.0
            state.trace = 0.0
            state.adaptation = 0.0
            state.refractory = 0.0
            state.energy = max(state.energy, 0.5)
        return discarded

    def run(
        self, experiences: Iterable[dict[str, float]], *, settle_ticks: int = 0
    ) -> list[StepReport]:
        reports = [self.step(experience) for experience in experiences]
        reports.extend(self.step() for _ in range(settle_ticks))
        return reports

    def outputs(self, label: str | None = None) -> dict[str, float]:
        return {
            neuron_id: neuron.state.output
            for neuron_id, neuron in self.neurons.items()
            if label is None or label in neuron.labels
        }

    def graph_summary(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "neurons": len(self.neurons),
            "connections": len(self.connections),
            "pending_signals": len(self._events),
            "mean_abs_weight": (
                sum(abs(c.weight) for c in self.connections.values())
                / len(self.connections)
                if self.connections
                else 0.0
            ),
            "mean_abs_surprise": (
                sum(abs(n.state.surprise) for n in self.neurons.values())
                / len(self.neurons)
                if self.neurons
                else 0.0
            ),
        }

    def save(self, path: str | Path) -> None:
        """Speichert den vollständigen Zustand im eigenen binären NVB-Format."""

        from .nvb_format import encode_brain_file

        destination = Path(path)
        if destination.suffix.lower() != ".nvb":
            raise ValueError("NVB-Zustände müssen die Dateiendung .nvb verwenden")
        encode_brain_file(self, destination)

    @classmethod
    def load(cls, path: str | Path) -> "NVBBrain":
        """Lädt und validiert einen vollständigen binären NVB-Zustand."""

        from .nvb_format import decode_brain_file

        source = Path(path)
        if source.suffix.lower() != ".nvb":
            raise ValueError("NVB-Zustände müssen die Dateiendung .nvb verwenden")
        return decode_brain_file(source)

    def _varied_dynamics(self) -> Dynamics:
        """Erzeugt keine identischen Neuronen, aber hält sie in stabilen Grenzen."""

        return Dynamics(
            leak=self._rng.uniform(0.62, 0.82),
            gain=self._rng.uniform(0.82, 1.18),
            bias=self._rng.uniform(-0.03, 0.03),
            curvature=self._rng.uniform(0.82, 1.25),
            memory_coupling=self._rng.uniform(0.06, 0.20),
            adaptation_coupling=self._rng.uniform(0.10, 0.26),
            trace_decay=self._rng.uniform(0.80, 0.93),
            prediction_rate=self._rng.uniform(0.045, 0.12),
            parameter_rate=self._rng.uniform(0.001, 0.0035),
            target_activity=self._rng.uniform(0.12, 0.25),
            energy_recovery=self._rng.uniform(0.03, 0.07),
            response_cost=self._rng.uniform(0.02, 0.05),
            refractory_decay=self._rng.uniform(0.58, 0.78),
            fire_threshold=self._rng.uniform(0.22, 0.36),
        )

    def _apply_change_contest(
        self,
        previous_outputs: dict[str, float],
        temporal_focus: dict[str, float],
        externally_focused: set[str],
    ) -> None:
        """Dämpft gewohnheitslaute Wörter zugunsten aktueller Zustandsänderung.

        Der Wettstreit verwendet keine Gewinnerzahl und keine Exponential- oder
        Softmaxfunktion. Jedes Wort erhält aus seiner eigenen Änderung relativ
        zur mittleren Gruppenänderung einen rationalen Durchlasswert.
        """

        word_ids = [
            neuron_id
            for neuron_id, neuron in self.neurons.items()
            if "word" in neuron.labels and "generated" not in neuron.labels
        ]
        if len(word_ids) < 2:
            return
        # Eine Zeitfaden-Ankunft ist nicht bloß weiterer Summenstrom. Sie prägt
        # eine begrenzte Fokusmarke auf den aktuellen Ausgang des Zielwortes.
        focus_marks: dict[str, float] = {}
        for neuron_id in word_ids:
            focus = temporal_focus.get(neuron_id, 0.0)
            mark = focus * 3.0 / (1.0 + 3.0 * abs(focus))
            focus_marks[neuron_id] = mark
            if mark:
                neuron = self.neurons[neuron_id]
                neuron.state.output = clamp(neuron.state.output + mark, -1.0, 1.0)

        changes = {
            neuron_id: abs(
                self.neurons[neuron_id].state.output
                - previous_outputs.get(neuron_id, 0.0)
            )
            for neuron_id in word_ids
        }
        pressure = sum(changes.values()) / len(changes)
        if pressure <= 1e-12:
            return
        for neuron_id in word_ids:
            neuron = self.neurons[neuron_id]
            relative = changes[neuron_id] / (changes[neuron_id] + pressure)
            if neuron_id in externally_focused:
                gate = 1.0
            elif abs(focus_marks[neuron_id]) > 1e-12:
                focus_share = abs(focus_marks[neuron_id]) / (
                    abs(focus_marks[neuron_id]) + pressure
                )
                gate = 0.68 + 0.32 * focus_share
            else:
                gate = 0.01 + 0.39 * relative * relative
            neuron.state.output *= gate
            if neuron.memory:
                neuron.memory[-1].output = neuron.state.output

    def _schedule_bounded_signals(self, focus_nodes: set[str]) -> None:
        outgoing: dict[str, list[Connection]] = {}
        for connection in self.connections.values():
            outgoing.setdefault(connection.source, []).append(connection)

        for source_id, connections in outgoing.items():
            temporal: list[tuple[Connection, float]] = []
            associative: list[tuple[Connection, float]] = []
            for connection in connections:
                effective = self._effective_transmission_weight(connection)
                target = self.neurons[connection.target]
                source = self.neurons[connection.source]
                if connection.frozen and (
                    "sequence" in source.labels or "sequence" in target.labels
                ):
                    temporal.append((connection, effective))
                else:
                    associative.append((connection, effective))
            self._schedule_signal_group(
                source_id,
                temporal,
                self.TEMPORAL_IMPULSE_BUDGET,
                carry_focus=source_id in focus_nodes,
            )
            self._schedule_signal_group(
                source_id,
                associative,
                self.ASSOCIATIVE_IMPULSE_BUDGET,
                carry_focus=False,
            )

    def _schedule_signal_group(
        self,
        source_id: str,
        weighted_connections: list[tuple[Connection, float]],
        budget: float,
        *,
        carry_focus: bool,
    ) -> None:
        total = sum(abs(weight) for _, weight in weighted_connections)
        scale = min(1.0, budget / total) if total > 0.0 else 1.0
        source_output = self.neurons[source_id].state.output
        for connection, weight in weighted_connections:
            signal = source_output * weight * scale
            if abs(signal) <= 1e-12:
                continue
            self._event_sequence += 1
            event_sequence = self._event_sequence
            heapq.heappush(
                self._events,
                (
                    self.tick + connection.delay,
                    event_sequence,
                    connection.source,
                    connection.target,
                    signal,
                ),
            )
            if carry_focus:
                self._focused_event_sequences.add(event_sequence)

    def _effective_transmission_weight(self, connection: Connection) -> float:
        source = self.neurons[connection.source]
        target = self.neurons[connection.target]
        if not connection.frozen:
            return connection.weight
        if "sequence" in target.labels or "sequence" in source.labels:
            magnitude = 0.22 + min(0.78, 2.0 * math.sqrt(connection.utility))
            return magnitude if connection.weight >= 0.0 else -magnitude
        return connection.weight

    def _observe_growth_candidates(self) -> None:
        ids = sorted(self.neurons)
        for source_id in ids:
            source = self.neurons[source_id]
            if abs(source.state.output) < 0.025:
                continue
            for target_id in ids:
                key = (source_id, target_id)
                if source_id == target_id or key in self.connections:
                    continue
                target = self.neurons[target_id]
                evidence = abs(source.state.trace * target.state.surprise)
                previous = self._growth_scores.get(key, 0.0)
                self._growth_scores[key] = (
                    self.config.growth_score_decay * previous
                    + (1.0 - self.config.growth_score_decay) * evidence
                )

    def _structural_update(
        self,
    ) -> tuple[
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
        tuple[str, ...],
    ]:
        pruned: list[tuple[str, str]] = []
        for key, connection in tuple(self.connections.items()):
            if (
                not connection.frozen
                and not self._is_reciprocal_grounding(connection)
                and connection.age >= self.config.prune_min_age
                and connection.utility < self.config.prune_utility
                and connection.quiet_ticks >= self.config.structural_interval
            ):
                del self.connections[key]
                pruned.append(key)

        grown: list[tuple[str, str]] = []
        outgoing_counts: dict[str, int] = {key: 0 for key in self.neurons}
        for source, _ in self.connections:
            outgoing_counts[source] += 1
        candidates = sorted(
            self._growth_scores.items(), key=lambda item: item[1], reverse=True
        )
        for (source, target), score in candidates:
            if score < self.config.growth_threshold:
                break
            if (source, target) in self.connections:
                continue
            if outgoing_counts.get(source, 0) >= self.config.max_connections_per_neuron:
                continue
            sign = 1.0 if self.neurons[source].state.trace * self.neurons[target].state.surprise >= 0 else -1.0
            self.connect(source, target, weight=sign * min(0.25, 0.04 + score))
            outgoing_counts[source] += 1
            grown.append((source, target))
            if len(grown) >= max(1, len(self.neurons) // 8):
                break
        for key in grown:
            self._growth_scores.pop(key, None)

        born: list[str] = []
        if (
            self.config.enable_neurogenesis
            and len(self.neurons) < self.config.max_neurons
            and self.tick - self._last_birth_tick >= self.config.neurogenesis_cooldown
            and self.neurons
        ):
            parent = max(
                self.neurons.values(), key=lambda neuron: neuron.state.plastic_pressure
            )
            if parent.state.plastic_pressure >= self.config.neurogenesis_threshold:
                child_id = self._spawn_from(parent)
                born.append(child_id)

        return tuple(grown), tuple(pruned), tuple(born)

    def _is_reciprocal_grounding(self, connection: Connection) -> bool:
        """Erkennt ein langfristiges Wort–Sinnes-Siegel ohne Zusatzspeicher."""

        reverse = (connection.target, connection.source)
        if reverse not in self.connections:
            return False
        source_labels = self.neurons[connection.source].labels
        target_labels = self.neurons[connection.target].labels
        return (
            "word" in source_labels
            and "sensation" in target_labels
        ) or (
            "sensation" in source_labels
            and "word" in target_labels
        )

    def _spawn_from(self, parent: VirtualNeuron) -> str:
        self._birth_sequence += 1
        child_id = f"{parent.neuron_id}.n{self._birth_sequence}"
        p = parent.dynamics
        jitter = lambda value, spread, low, high: clamp(
            value * self._rng.uniform(1.0 - spread, 1.0 + spread), low, high
        )
        dynamics = Dynamics(
            leak=jitter(p.leak, 0.08, 0.2, 0.95),
            gain=jitter(p.gain, 0.12, 0.15, 3.5),
            bias=clamp(p.bias + self._rng.uniform(-0.04, 0.04), -1.5, 1.5),
            curvature=jitter(p.curvature, 0.1, 0.4, 2.5),
            memory_coupling=jitter(p.memory_coupling, 0.15, 0.0, 0.6),
            adaptation_coupling=jitter(p.adaptation_coupling, 0.15, 0.0, 0.8),
            trace_decay=jitter(p.trace_decay, 0.04, 0.4, 0.98),
            prediction_rate=jitter(p.prediction_rate, 0.15, 0.005, 0.5),
            parameter_rate=p.parameter_rate,
            target_activity=p.target_activity,
            energy_recovery=p.energy_recovery,
            response_cost=p.response_cost,
            refractory_decay=p.refractory_decay,
            fire_threshold=p.fire_threshold,
        )
        child = self.add_neuron(
            child_id,
            dynamics=dynamics,
            labels=parent.labels | {"generated"},
            memory_capacity=parent.memory_capacity,
        )
        child.state.prediction = parent.state.prediction * 0.5
        self.connect(parent.neuron_id, child_id, weight=0.12)
        self.connect(child_id, parent.neuron_id, weight=-0.06)
        parent.state.plastic_pressure *= 0.5
        self._last_birth_tick = self.tick
        return child_id
