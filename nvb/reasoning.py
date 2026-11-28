"""Auftragserfahrungen und ein begrenzter dynamischer Gedankenraum.

Dies ist bewusst kein vortrainierter Sprachgenerator. Das NVB erinnert
geloeste Auftraege, verknuepft deren Begriffe im Neuronengraphen und waehlt bei
einem neuen Auftrag nur wenige passende Erfahrungen aus dem NVBA-Archiv aus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .brain import NVBBrain
from .evaluation import ensure_outcome_neurons, path_reliability
from .language import LanguageExperience, LanguageLearner, tokenize
from .material import MaterialArchive, MaterialKind, MaterialUnit
from .procedure import ProcedureEngine
from .semantic import SemanticMemory

if TYPE_CHECKING:
    from .paging import NeuralPageStore


@dataclass(frozen=True, slots=True)
class Thought:
    unit_id: int
    request: str
    answer: str
    archive_similarity: float
    neural_support: float
    total_score: float


@dataclass(frozen=True, slots=True)
class TaskResult:
    request: str
    answer: str | None
    confidence: float
    thoughts: tuple[Thought, ...]
    reason: str
    steps: tuple["TaskStep", ...] = ()
    procedure_id: str | None = None


@dataclass(frozen=True, slots=True)
class TaskStep:
    request: str
    answer: str | None
    confidence: float
    reason: str


class TaskLearner:
    """Konsolidiert einen Auftrag und sein Ergebnis als lokale Episode."""

    def __init__(
        self,
        brain: NVBBrain,
        archive_fingerprint: int,
        page_store: "NeuralPageStore | None" = None,
    ) -> None:
        self.brain = brain
        self.archive_fingerprint = archive_fingerprint
        self.page_store = page_store
        self.language = LanguageLearner(brain)

    def observe(self, unit: MaterialUnit) -> str:
        if unit.kind != MaterialKind.TASK or not unit.expected:
            raise ValueError("Eine Auftragserfahrung benoetigt Auftrag und Ergebnis")
        request_tokens = self.language.observe(LanguageExperience(unit.text))
        result_tokens = self.language.observe(LanguageExperience(unit.expected))
        episode_id = task_neuron_id(self.archive_fingerprint, unit.unit_id)
        if (
            self.page_store is not None
            and episode_id not in self.brain.neurons
            and self.page_store.contains(unit.unit_id)
        ):
            self.page_store.load_episode(self.brain, unit.unit_id)
        if episode_id not in self.brain.neurons:
            self.brain.add_neuron(
                episode_id,
                labels={"task_episode"},
                memory_capacity=64,
            )
        for token in dict.fromkeys(request_tokens):
            connection = self._connection(f"word:{token.lower()}", episode_id, 0.07)
            connection.utility = min(2.0, connection.utility + 0.04)
        for token in dict.fromkeys(result_tokens):
            connection = self._connection(episode_id, f"word:{token.lower()}", 0.09)
            connection.utility = min(2.0, connection.utility + 0.04)

        # Eine lokale Aktivitaetsfolge praegt die Episode ein. Es gibt keinen
        # globalen Fehler und keine Rueckwaertspropagation.
        request_pulse = {
            f"word:{token.lower()}": 0.7 for token in dict.fromkeys(request_tokens)
        }
        self.brain.step(request_pulse)
        self.brain.step({episode_id: 0.85})
        self.brain.step(
            {f"word:{token.lower()}": 0.65 for token in dict.fromkeys(result_tokens)}
        )
        self.brain.step()
        if self.page_store is not None:
            self.page_store.store_episode(self.brain, unit, evict=True)
        return episode_id

    def _connection(self, source: str, target: str, weight: float):
        existing = self.brain.connections.get((source, target))
        if existing is not None:
            return existing
        return self.brain.connect(
            source,
            target,
            weight=weight,
            delay=1,
            learning_rate=0.012,
            frozen=False,
        )


class DynamicTaskSolver:
    """Ruft nur einen kleinen, auftragsbezogenen Erfahrungsraum auf."""

    def __init__(
        self,
        brain: NVBBrain,
        archive: MaterialArchive,
        *,
        max_thoughts: int = 6,
        minimum_confidence: float = 0.18,
        page_store: "NeuralPageStore | None" = None,
    ) -> None:
        if max_thoughts <= 0:
            raise ValueError("max_thoughts muss positiv sein")
        self.brain = brain
        self.archive = archive
        self.max_thoughts = max_thoughts
        self.minimum_confidence = minimum_confidence
        self.page_store = page_store
        ensure_outcome_neurons(brain)

    def solve(self, request: str) -> TaskResult:
        clauses = decompose_request(request)
        if len(clauses) == 1:
            return self._solve_single(clauses[0])
        results = tuple(self._solve_single(clause) for clause in clauses)
        steps = tuple(
            TaskStep(result.request, result.answer, result.confidence, result.reason)
            for result in results
        )
        complete = all(result.answer is not None for result in results)
        answer = (
            " | ".join(result.answer or "[noch unbekannt]" for result in results)
            if complete
            else None
        )
        confidence = min((result.confidence for result in results), default=0.0)
        thoughts = tuple(
            thought
            for result in results
            for thought in result.thoughts
        )[: self.max_thoughts]
        return TaskResult(
            request,
            answer,
            confidence,
            thoughts,
            (
                "Alle Teilschritte wurden aus gelernten Erfahrungen bearbeitet."
                if complete
                else "Mindestens ein Teilschritt ist noch nicht ausreichend gelernt."
            ),
            steps,
        )

    def _solve_single(self, request: str) -> TaskResult:
        tokens = tokenize(request)
        if not tokens:
            return TaskResult(request, None, 0.0, (), "Der Auftrag enthält keine Begriffe.")
        semantic = SemanticMemory(self.brain).answer(request)
        if semantic is not None:
            return TaskResult(
                request,
                semantic.answer,
                semantic.confidence,
                (),
                semantic.reason,
                procedure_id=semantic.path_id,
            )
        procedure = ProcedureEngine(
            self.brain, self.archive, self.page_store
        ).solve(request)
        if procedure is not None:
            if procedure.answer is None or procedure.procedure_id is None:
                if procedure.operation == "unreliable":
                    return TaskResult(
                        request,
                        None,
                        procedure.confidence,
                        (),
                        (
                            "Der passende Prozedurpfad wurde lokal wiederholt als "
                            "fehlerhaft erlebt und tritt deshalb zurück."
                        ),
                        procedure_id=procedure.procedure_id,
                    )
                return TaskResult(
                    request,
                    None,
                    0.0,
                    (),
                    (
                        "Mehrere Verfahren erklären die Erfahrungen gleich gut; "
                        "das NVB verweigert eine unbelegte Auswahl."
                    ),
                )
            procedure_name = {
                "extract": "Extraktionsverfahren",
                "reverse": "Umkehrverfahren",
                "append": "Anhängeverfahren",
                "prepend": "Voranstellverfahren",
                "remove_end": "Endkürzungsverfahren",
                "remove_start": "Anfangskürzungsverfahren",
                "add": "Additionsverfahren",
                "subtract": "Subtraktionsverfahren",
                "multiply": "Multiplikationsverfahren",
                "maximum": "Maximumverfahren",
                "minimum": "Minimumverfahren",
            }.get(procedure.operation, "Prozedurverfahren")
            return TaskResult(
                request,
                procedure.answer,
                procedure.confidence,
                (),
                (
                    f"Übertragenes {procedure_name} aus den Erfahrungen "
                    + ", ".join(f"#{unit_id}" for unit_id in procedure.evidence_ids)
                    + "."
                ),
                procedure_id=procedure.procedure_id,
            )
        loaded_ids: list[int] = []
        if self.page_store is None:
            learned_ids = self._learned_task_ids()
            candidates = tuple(
                (match.score, match.unit)
                for match in self.archive.retrieve(
                    request,
                    limit=self.max_thoughts * 3,
                    kind=MaterialKind.TASK,
                    allowed_unit_ids=learned_ids,
                )
            )
        else:
            candidates_list: list[tuple[float, MaterialUnit]] = []
            for match in self.page_store.search(
                request, limit=self.max_thoughts * 3
            ):
                unit = self.archive.read_unit_id(match.unit_id)
                if unit.kind != MaterialKind.TASK:
                    continue
                self.page_store.load_episode(self.brain, unit.unit_id)
                loaded_ids.append(unit.unit_id)
                candidates_list.append((match.score, unit))
            candidates = tuple(candidates_list)
        try:
            thoughts: list[Thought] = []
            for archive_score, unit in candidates:
                episode_id = task_neuron_id(self.archive.fingerprint, unit.unit_id)
                if episode_id not in self.brain.neurons:
                    continue
                support = self._neural_support(tokens, episode_id)
                total = 0.45 * archive_score + 0.55 * support
                total *= 0.55 + 0.90 * path_reliability(
                    self.brain, episode_id
                )
                thoughts.append(
                    Thought(
                        unit.unit_id,
                        unit.text,
                        unit.expected,
                        archive_score,
                        support,
                        total,
                    )
                )
            thoughts.sort(key=lambda thought: (-thought.total_score, thought.unit_id))
            thoughts = thoughts[: self.max_thoughts]
            if not thoughts:
                return TaskResult(
                    request,
                    None,
                    0.0,
                    (),
                    "Keine bereits gelernte Auftragserfahrung passt.",
                )

            # Der begrenzte Gedankenraum wird auch elektrisch aktiviert. Nur im
            # Auftrag vorhandene Wortneuronen und geladene Episoden nehmen teil.
            pulse = {
                f"word:{token.lower()}": 0.65
                for token in dict.fromkeys(tokens)
                if f"word:{token.lower()}" in self.brain.neurons
            }
            if pulse:
                self.brain.step(pulse)
                self.brain.step()

            best = thoughts[0]
            runner_up = thoughts[1].total_score if len(thoughts) > 1 else 0.0
            separation = max(0.0, best.total_score - runner_up)
            confidence = min(1.0, best.total_score * (0.82 + 0.18 * separation))
            if confidence < self.minimum_confidence:
                return TaskResult(
                    request,
                    None,
                    confidence,
                    tuple(thoughts),
                    "Die vorhandenen Erfahrungen sind zu schwach oder widersprüchlich.",
                )
            return TaskResult(
                request,
                best.answer,
                confidence,
                tuple(thoughts),
                "Ergebnis aus der stärksten gelernten Auftragserfahrung.",
            )
        finally:
            if self.page_store is not None:
                for unit_id in loaded_ids:
                    self.page_store.save_and_evict(self.brain, unit_id)

    def _learned_task_ids(self) -> set[int]:
        prefix = f"task:{self.archive.fingerprint:016x}:"
        learned: set[int] = set()
        for neuron_id, neuron in self.brain.neurons.items():
            if "task_episode" not in neuron.labels or not neuron_id.startswith(prefix):
                continue
            try:
                learned.add(int(neuron_id[len(prefix) :]))
            except ValueError:
                continue
        return learned

    def _neural_support(self, tokens: tuple[str, ...], episode_id: str) -> float:
        strength = 0.0
        unique = tuple(dict.fromkeys(token.lower() for token in tokens))
        task_degrees: dict[str, int] = {}
        for token in unique:
            word_id = f"word:{token}"
            task_degrees[token] = sum(
                1
                for connection in self.brain.connections.values()
                if connection.source == word_id
                and "task_episode"
                in self.brain.neurons[connection.target].labels
            )
        total_specificity = sum(
            1.0 / degree for degree in task_degrees.values() if degree
        )
        matched_specificity = 0.0
        known = 0
        for token in unique:
            connection = self.brain.connections.get((f"word:{token}", episode_id))
            if connection is None:
                continue
            known += 1
            matched_specificity += 1.0 / task_degrees[token]
            strength += min(1.0, abs(connection.weight) + connection.utility)
        if total_specificity == 0.0:
            return 0.0
        specificity = matched_specificity / total_specificity
        local_strength = strength / known if known else 0.0
        return 0.82 * specificity + 0.18 * local_strength


def task_neuron_id(archive_fingerprint: int, unit_id: int) -> str:
    return f"task:{archive_fingerprint:016x}:{unit_id}"


def decompose_request(request: str) -> tuple[str, ...]:
    """Zerlegt explizite Schrittketten ohne vorgefertigten Sprachparser."""

    normalized = " ".join(request.strip().split())
    if not normalized:
        return (request,)
    pieces = re.split(
        r"\s+(?:und\s+dann|danach|then)\s+|;",
        normalized,
        flags=re.IGNORECASE,
    )
    return tuple(piece.strip(" ,") for piece in pieces if piece.strip(" ,")) or (
        normalized,
    )
