"""Kontinuierliches Gesprächslernen für das NVB.

Der Dialog verwendet weder ein Sprachmodell noch einen externen Intent-
Klassifikator. Wenige nachvollziehbare Reize aktivieren eigene Intent-Neuronen;
Inhalt, Korrekturen und Pfadbewertungen laufen danach durch dieselben lokalen
Lernwege wie vorbereitetes Material.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .brain import NVBBrain
from .evaluation import SolutionEvaluator
from .language import LanguageExperience, LanguageLearner, tokenize
from .material import MaterialArchive, MaterialKind, append_material
from .paging import NeuralPageStore
from .reasoning import DynamicTaskSolver, TaskLearner, TaskResult
from .semantic import SemanticMemory


INTENT_TASK = "dialogue:intent:task"
INTENT_STATEMENT = "dialogue:intent:statement"
INTENT_FEEDBACK = "dialogue:intent:feedback"
INTENT_CORRECTION = "dialogue:intent:correction"

_AFFIRMATIONS = {
    "ja",
    "richtig",
    "korrekt",
    "stimmt",
    "yes",
    "right",
    "correct",
}
_NEGATIONS = {"nein", "falsch", "no", "wrong", "incorrect"}
_REQUEST_CUES = {
    "was",
    "wie",
    "wer",
    "wo",
    "wann",
    "welche",
    "welcher",
    "welches",
    "warum",
    "nenne",
    "sage",
    "sag",
    "zeige",
    "berechne",
    "addiere",
    "subtrahiere",
    "multipliziere",
    "übersetze",
    "wiederhole",
    "drehe",
    "what",
    "how",
    "who",
    "where",
    "when",
    "which",
    "why",
    "name",
    "tell",
    "show",
    "calculate",
    "translate",
    "repeat",
    "reverse",
    "plural",
    "first",
}
_CORRECTION_MARKERS = (
    "die richtige antwort ist",
    "richtig ist",
    "korrekt ist",
    "die antwort ist",
    "correct answer is",
    "the correct answer is",
    "correct is",
    "the answer is",
)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    utterance: str
    intent: str
    response: str
    answer: str | None = None
    confidence: float = 0.0
    learned_unit_id: int | None = None


@dataclass(slots=True)
class _PendingTurn:
    request: str
    result: TaskResult
    awaiting_correction: bool = False
    feedback_recorded: bool = False


class ConversationEngine:
    """Haelt den unmittelbaren Dialogkontext und lernt nach jedem Zug."""

    def __init__(
        self,
        brain: NVBBrain,
        archive_path: str | Path,
        page_store: NeuralPageStore,
        *,
        max_thoughts: int = 6,
    ) -> None:
        self.brain = brain
        self.archive_path = Path(archive_path)
        self.archive = MaterialArchive(self.archive_path)
        if page_store.archive_fingerprint != self.archive.fingerprint:
            raise ValueError("Neuronenseiten und Gesprächsarchiv passen nicht zusammen")
        self.page_store = page_store
        self.max_thoughts = max_thoughts
        self.language = LanguageLearner(brain)
        self.semantic = SemanticMemory(brain)
        self.pending: _PendingTurn | None = None
        self.page_store.consolidate_active(self.brain, self.archive)
        self._ensure_intent_neurons()

    def process(self, utterance: str) -> ConversationTurn:
        text = " ".join(utterance.strip().split())
        if not text:
            return ConversationTurn(utterance, "empty", "Ich habe keine Eingabe erhalten.")

        words = tokenize(text)
        correction = self._extract_correction(text)
        if self.pending is not None:
            if correction:
                return self._learn_correction(text, correction)
            if self.pending.awaiting_correction:
                if self._classify(text, words) != "task":
                    return self._learn_correction(text, text.strip(" .,:;!?\"'"))
                # Eine neue erkennbare Frage ersetzt den unbeantworteten Zug,
                # statt als dessen vermeintliche Lösung gespeichert zu werden.
                self.pending = None
            if self.pending is not None and self._is_feedback(words, _NEGATIONS):
                self._activate_intent(INTENT_FEEDBACK, 1.0)
                reliability = self._record_feedback(False)
                self.pending.awaiting_correction = True
                suffix = (
                    f" Die lokale Pfadzuverlässigkeit liegt jetzt bei {reliability:.3f}."
                    if reliability is not None
                    else ""
                )
                return ConversationTurn(
                    text,
                    "negative_feedback",
                    "Verstanden: Die Antwort war falsch. Was ist die richtige Antwort?"
                    + suffix,
                )
            if self.pending is not None and self._is_feedback(words, _AFFIRMATIONS):
                self._activate_intent(INTENT_FEEDBACK, 1.0)
                reliability = self._record_feedback(True)
                self.pending = None
                suffix = (
                    f" Lokale Pfadzuverlässigkeit: {reliability:.3f}."
                    if reliability is not None
                    else ""
                )
                return ConversationTurn(
                    text,
                    "positive_feedback",
                    "Die erfolgreiche Lösung wurde lokal bestärkt." + suffix,
                )

        taught = self._parse_direct_teaching(text)
        if taught is not None:
            request, answer = taught
            return self._teach_pair(text, request, answer, "direct_teaching")

        intent = self._classify(text, words)
        if intent == "statement":
            self._activate_intent(INTENT_STATEMENT, 0.85)
            unit = append_material(self.archive_path, MaterialKind.TEXT, text)
            self.language.observe(LanguageExperience(text))
            semantic = self.semantic.observe(text)
            self._refresh_archive()
            self.pending = None
            discourse_count = len(semantic.discourse_nodes)
            discourse_text = (
                "1 Diskursverbindung"
                if discourse_count == 1
                else f"{discourse_count} Diskursverbindungen"
            )
            detail = (
                f" Dabei entstanden {len(semantic.facts)} semantische Fakten"
                f" und {discourse_text}."
                if semantic.facts
                else ""
            )
            return ConversationTurn(
                text,
                "statement",
                "Ich habe diese Aussage als neue Spracherfahrung aufgenommen." + detail,
                learned_unit_id=unit.unit_id,
            )

        self._activate_intent(INTENT_TASK, 0.9)
        result = DynamicTaskSolver(
            self.brain,
            self.archive,
            max_thoughts=self.max_thoughts,
            page_store=self.page_store,
        ).solve(text)
        awaiting = result.answer is None
        self.pending = _PendingTurn(text, result, awaiting_correction=awaiting)
        if result.answer is None:
            return ConversationTurn(
                text,
                "task_unknown",
                (
                    "Das kann ich noch nicht ausreichend lösen. "
                    "Bitte nenne mir direkt die richtige Antwort."
                ),
                confidence=result.confidence,
            )
        return ConversationTurn(
            text,
            "task",
            result.answer,
            answer=result.answer,
            confidence=result.confidence,
        )

    def status(self) -> str:
        procedures = sum(
            "procedure" in neuron.labels for neuron in self.brain.neurons.values()
        )
        rules = sum(
            "procedure" in neuron.labels
            and any(label.startswith("procedure_rule:") for label in neuron.labels)
            for neuron in self.brain.neurons.values()
        )
        semantic_facts = sum(
            "semantic_fact" in neuron.labels for neuron in self.brain.neurons.values()
        )
        return (
            f"Neuronen={len(self.brain.neurons)}, "
            f"Verbindungen={len(self.brain.connections)}, "
            f"Erfahrungen={self.archive.count}, "
            f"Auftragsseiten={self.page_store.page_count}, "
            f"Prozeduren={procedures}, Regeln={rules}, "
            f"semantische Fakten={semantic_facts}"
        )

    def _classify(self, text: str, words: tuple[str, ...]) -> str:
        task_score = 0.0
        statement_score = 0.0
        if "?" in text:
            task_score += 0.62
        if words and words[0] in _REQUEST_CUES:
            task_score += 0.48
        if text.endswith((".", "!")) and "?" not in text:
            statement_score += 0.34
        matches = self.page_store.search(text, limit=1)
        if matches and matches[0].score >= 0.42:
            task_score += 0.34 * matches[0].score
        # Eine unmarkierte Aussage ist der sichere Standard: Sie wird gelernt,
        # aber nicht als angeblich verstandener Auftrag ausgefuehrt.
        if task_score >= 0.42 and task_score > statement_score:
            return "task"
        return "statement"

    def _record_feedback(self, successful: bool) -> float | None:
        if self.pending is None or self.pending.feedback_recorded:
            return None
        result = self.pending.result
        evaluator = SolutionEvaluator(self.brain, self.page_store)
        reliability: float | None = None
        if result.procedure_id is not None:
            reliability = evaluator.record_path(result.procedure_id, successful)
        elif result.thoughts:
            reliability = evaluator.record_episode(result.thoughts[0].unit_id, successful)
        self.pending.feedback_recorded = True
        return reliability

    def _learn_correction(self, utterance: str, answer: str) -> ConversationTurn:
        if self.pending is None:
            raise RuntimeError("Korrektur ohne offenen Gesprächsschritt")
        request = self.pending.request
        if not self.pending.feedback_recorded and self.pending.result.answer is not None:
            self._record_feedback(False)
        return self._teach_pair(utterance, request, answer, "correction")

    def _teach_pair(
        self,
        utterance: str,
        request: str,
        answer: str,
        intent: str,
    ) -> ConversationTurn:
        if not request.strip() or not answer.strip():
            return ConversationTurn(
                utterance,
                "invalid_teaching",
                "Auftrag und richtige Antwort muessen beide Inhalt enthalten.",
            )
        self._activate_intent(INTENT_CORRECTION, 1.0)
        unit = append_material(
            self.archive_path,
            MaterialKind.TASK,
            request,
            answer,
            context="conversation",
        )
        self._refresh_archive()
        TaskLearner(
            self.brain, self.archive.fingerprint, self.page_store
        ).observe(unit)
        self.pending = None
        return ConversationTurn(
            utterance,
            intent,
            f"Gelernt: {request} -> {answer}",
            answer=answer,
            confidence=1.0,
            learned_unit_id=unit.unit_id,
        )

    def _refresh_archive(self) -> None:
        refreshed = MaterialArchive(self.archive_path)
        if refreshed.fingerprint != self.archive.fingerprint:
            raise RuntimeError("Archividentität hat sich im Gespräch verändert")
        self.archive = refreshed

    def _extract_correction(self, text: str) -> str | None:
        folded = text.casefold()
        for marker in _CORRECTION_MARKERS:
            position = folded.find(marker)
            if position < 0:
                continue
            answer = text[position + len(marker) :].strip(" .,:;!?\"'")
            if answer:
                return answer
        return None

    def _parse_direct_teaching(self, text: str) -> tuple[str, str] | None:
        folded = text.casefold()
        if not (folded.startswith("lerne:") or folded.startswith("teach:")):
            return None
        body = text.split(":", 1)[1].strip()
        separator = "=>" if "=>" in body else "->" if "->" in body else ""
        if not separator:
            return None
        request, answer = body.split(separator, 1)
        if request.strip() and answer.strip():
            return request.strip(), answer.strip()
        return None

    def _is_feedback(self, words: tuple[str, ...], vocabulary: set[str]) -> bool:
        if not words or len(words) > 5:
            return False
        if words[0] in _REQUEST_CUES:
            return False
        return any(word in vocabulary for word in words)

    def _ensure_intent_neurons(self) -> None:
        for neuron_id, label in (
            (INTENT_TASK, "task_intent"),
            (INTENT_STATEMENT, "statement_intent"),
            (INTENT_FEEDBACK, "feedback_intent"),
            (INTENT_CORRECTION, "correction_intent"),
        ):
            if neuron_id not in self.brain.neurons:
                self.brain.add_neuron(
                    neuron_id,
                    labels={"dialogue_intent", label},
                    memory_capacity=96,
                )

    def _activate_intent(self, neuron_id: str, strength: float) -> None:
        self.brain.step({neuron_id: strength})
        self.brain.step()
