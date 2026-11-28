"""Erfahrungsgebundenes Wortlernen auf dem dynamischen NVB-Graphen.

Der Lerner erhält rohe Zeichenfolgen und optional gleichzeitig auftretende,
neutral benannte Sinneskanäle. Er erhält keine Sprachlabels, Wortklassen oder
Übersetzungspaare. Sprachgruppen entstehen aus Sequenzverbindungen;
wortübergreifende Bedeutung entsteht aus ähnlichen Sinnesprofilen.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from .brain import NVBBrain


@dataclass(frozen=True, slots=True)
class LanguageExperience:
    utterance: str
    sensations: tuple[str, ...] = ()


# Die q-Kanäle sind absichtlich bedeutungsfrei. Gleiche Kanäle bedeuten nur,
# dass zwei Wörter in vergleichbaren Erfahrungen gehört wurden.
DEFAULT_EXPERIENCES: tuple[LanguageExperience, ...] = (
    LanguageExperience("the cat drinks water"),
    LanguageExperience("the dog drinks water"),
    LanguageExperience("the child drinks milk"),
    LanguageExperience("the child eats bread"),
    LanguageExperience("the cat sees the dog"),
    LanguageExperience("the dog sleeps"),
    LanguageExperience("die katze trinkt wasser"),
    LanguageExperience("der hund trinkt wasser"),
    LanguageExperience("das kind trinkt milch"),
    LanguageExperience("das kind isst brot"),
    LanguageExperience("die katze sieht den hund"),
    LanguageExperience("der hund schläft"),
    LanguageExperience("cat", ("q01", "q02", "q21")),
    LanguageExperience("katze", ("q01", "q02", "q21")),
    LanguageExperience("dog", ("q03", "q04", "q21")),
    LanguageExperience("hund", ("q03", "q04", "q21")),
    LanguageExperience("child", ("q05", "q06", "q22")),
    LanguageExperience("kind", ("q05", "q06", "q22")),
    LanguageExperience("water", ("q07", "q08", "q23")),
    LanguageExperience("wasser", ("q07", "q08", "q23")),
    LanguageExperience("milk", ("q09", "q10", "q23")),
    LanguageExperience("milch", ("q09", "q10", "q23")),
    LanguageExperience("bread", ("q11", "q12", "q24")),
    LanguageExperience("brot", ("q11", "q12", "q24")),
    LanguageExperience("drinks", ("q13", "q14", "q25")),
    LanguageExperience("trinkt", ("q13", "q14", "q25")),
    LanguageExperience("eats", ("q15", "q16", "q25")),
    LanguageExperience("isst", ("q15", "q16", "q25")),
    LanguageExperience("sees", ("q17", "q18", "q25")),
    LanguageExperience("sieht", ("q17", "q18", "q25")),
    LanguageExperience("sleeps", ("q19", "q20", "q25")),
    LanguageExperience("schläft", ("q19", "q20", "q25")),
)


def tokenize(text: str) -> tuple[str, ...]:
    """Eigener Unicode-Tokenizer für deutsche und englische Wortformen.

    NFKC vereinheitlicht unter anderem typografische Unicode-Varianten. Anders
    als ``casefold`` bewahrt ``lower`` das deutsche ``ß`` als eigenes Zeichen.
    Apostrophe bleiben nur innerhalb eines Wortes erhalten; Satzzeichen,
    Bindestriche und Ziffern begrenzen Wörter.
    """

    tokens: list[str] = []
    current: list[str] = []
    normalized = unicodedata.normalize("NFKC", text).lower()
    for index, character in enumerate(normalized):
        combining_mark = unicodedata.category(character).startswith("M")
        apostrophe_inside_word = (
            character in {"'", "’"}
            and bool(current)
            and index + 1 < len(normalized)
            and normalized[index + 1].isalpha()
        )
        if character.isalpha() or (combining_mark and current) or apostrophe_inside_word:
            current.append("'" if character == "’" else character)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


class LanguageLearner:
    """Erzeugt und untersucht Wort-, Sequenz- und Sinnesneuronen."""

    def __init__(self, brain: NVBBrain) -> None:
        self.brain = brain

    def train(
        self, experiences: Iterable[LanguageExperience], *, epochs: int = 1
    ) -> None:
        if epochs < 0:
            raise ValueError("epochs darf nicht negativ sein")
        material = tuple(experiences)
        for _ in range(epochs):
            for experience in material:
                self.observe(experience)

    def observe(self, experience: LanguageExperience) -> tuple[str, ...]:
        tokens = tokenize(experience.utterance)
        if not tokens:
            return ()
        word_ids = [self._ensure_word(token) for token in tokens]
        sense_ids = [self._ensure_sensation(name) for name in experience.sensations]

        for source, target in zip(word_ids, word_ids[1:]):
            sequence = self._ensure_sequence(source, target)
            self._ensure_connection(source, sequence, weight=0.035, frozen=True)
            self._ensure_connection(sequence, target, weight=0.035, frozen=True)
            self._mark_temporal_experience(source, sequence)
            self._mark_temporal_experience(sequence, target)

        for word_id in word_ids:
            for sense_id in sense_ids:
                # Nullstart: Eine bloß angelegte Verbindung zählt noch nicht als
                # Wissen. Erst gemeinsame Aktivität erzeugt Gewicht und Evidenz.
                self._ensure_connection(word_id, sense_id, weight=0.0)
                self._ensure_connection(sense_id, word_id, weight=0.0)

        for word_id in word_ids:
            pulse = {word_id: 1.0}
            pulse.update({sense_id: 0.62 for sense_id in sense_ids})
            self.brain.step(pulse)
        # Zwei Ruhephasen liefern verzögerte Signale aus und trennen Episoden.
        self.brain.step({sense_id: 0.18 for sense_id in sense_ids})
        self.brain.step()
        return tokens

    def words(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                self._token(neuron_id)
                for neuron_id, neuron in self.brain.neurons.items()
                if "word" in neuron.labels and "generated" not in neuron.labels
            )
        )

    def knows(self, token: str) -> bool:
        neuron = self.brain.neurons.get(self._word_id(token))
        return neuron is not None and "word" in neuron.labels

    def semantic_similarity(self, first: str, second: str) -> float:
        return _profile_similarity(
            self.sensory_profile(first), self.sensory_profile(second)
        )

    def grounding_strength(self, token: str) -> float:
        profile = self.sensory_profile(token)
        return math.sqrt(sum(value * value for value in profile.values()))

    def language_groups(self) -> tuple[tuple[str, ...], ...]:
        """Findet getrennte Wortinseln nur aus gelernten Sequenzpfaden."""

        word_ids = {
            neuron_id
            for neuron_id, neuron in self.brain.neurons.items()
            if "word" in neuron.labels and "generated" not in neuron.labels
        }
        adjacency = {word_id: set() for word_id in word_ids}
        for sequence_id, sequence in self.brain.neurons.items():
            if "sequence" not in sequence.labels or "generated" in sequence.labels:
                continue
            neighbors: set[str] = set()
            for (source, target), connection in self.brain.connections.items():
                if not connection.frozen:
                    continue
                if source == sequence_id and target in word_ids:
                    neighbors.add(target)
                if target == sequence_id and source in word_ids:
                    neighbors.add(source)
            for first in neighbors:
                adjacency[first].update(neighbors - {first})

        groups: list[tuple[str, ...]] = []
        unseen = set(word_ids)
        while unseen:
            start = min(unseen)
            stack = [start]
            component: set[str] = set()
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                unseen.discard(current)
                stack.extend(adjacency[current] - component)
            groups.append(tuple(sorted(self._token(item) for item in component)))
        groups.sort(key=lambda group: (-len(group), group))
        return tuple(groups)

    def equivalent_candidates(
        self, *, limit: int = 12, minimum_similarity: float = 0.55
    ) -> tuple[tuple[str, str, float], ...]:
        """Sucht ähnliche Bedeutungsprofile zwischen den zwei größten Gruppen."""

        groups = self.language_groups()
        if len(groups) < 2:
            return ()
        left, right = groups[0], groups[1]
        candidates: list[tuple[float, str, str]] = []
        for first in left:
            first_profile = self.sensory_profile(first)
            if not first_profile:
                continue
            for second in right:
                second_profile = self.sensory_profile(second)
                if not second_profile:
                    continue
                score = _profile_similarity(first_profile, second_profile)
                if score >= minimum_similarity:
                    candidates.append((score, first, second))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        # Ein Wort darf in einer Ergebnisliste nur einmal vergeben werden.
        used_left: set[str] = set()
        used_right: set[str] = set()
        result: list[tuple[str, str, float]] = []
        for score, first, second in candidates:
            if first in used_left or second in used_right:
                continue
            used_left.add(first)
            used_right.add(second)
            result.append((first, second, score))
            if len(result) >= limit:
                break
        return tuple(result)

    def sensory_profile(self, token: str) -> dict[str, float]:
        word_id = self._word_id(token)
        if word_id not in self.brain.neurons:
            return {}
        profile: dict[str, float] = {}
        for sense_id, neuron in self.brain.neurons.items():
            if "sensation" not in neuron.labels or "generated" in neuron.labels:
                continue
            outward = self.brain.connections.get((word_id, sense_id))
            inward = self.brain.connections.get((sense_id, word_id))
            # Strukturplastizität kann zufällig eine einzelne gerichtete Kante
            # wachsen lassen. Als geerdete Erfahrung zählt erst eine
            # wechselseitige Beziehung zwischen Wort und Sinnesrepräsentation.
            if outward is not None and inward is not None:
                profile[sense_id] = (
                    abs(outward.weight) + abs(inward.weight)
                ) / 2.0
        return profile

    def _ensure_word(self, token: str) -> str:
        neuron_id = self._word_id(token)
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(neuron_id, labels={"word"}, memory_capacity=128)
        # Aeltere NVB-Staende verwendeten ``casefold`` und speicherten ß daher
        # als ss. Der alte Knoten bleibt fuer ausgelagerte Seiten erreichbar,
        # wird aber eindeutig als Alias an die korrekte Schreibform gebunden.
        legacy_id = f"word:{token.casefold()}"
        if legacy_id != neuron_id and legacy_id in self.brain.neurons:
            self.brain.neurons[legacy_id].labels.add("orthography_alias")
            self.brain.neurons[neuron_id].labels.add("orthography_canonical")
            self._ensure_connection(legacy_id, neuron_id, weight=0.035, frozen=True)
            self._ensure_connection(neuron_id, legacy_id, weight=0.035, frozen=True)
        return neuron_id

    def _ensure_sensation(self, name: str) -> str:
        neuron_id = f"sense:{name}"
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id, labels={"sensation"}, memory_capacity=64
            )
        return neuron_id

    def _ensure_sequence(self, source: str, target: str) -> str:
        neuron_id = f"sequence:{source}>{target}"
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id, labels={"sequence"}, memory_capacity=48
            )
        return neuron_id

    def _ensure_connection(
        self, source: str, target: str, *, weight: float, frozen: bool = False
    ) -> None:
        if (source, target) not in self.brain.connections:
            self.brain.connect(
                source,
                target,
                weight=weight,
                delay=1,
                learning_rate=0.018,
                frozen=frozen,
            )

    def _mark_temporal_experience(self, source: str, target: str) -> None:
        """Schreibt eine kleine lokale Häufigkeitsspur in den Zeitfaden."""

        connection = self.brain.connections[(source, target)]
        connection.utility = min(2.0, connection.utility + 0.015)

    @staticmethod
    def _word_id(token: str) -> str:
        # ``casefold`` wuerde ß in ``ss`` verwandeln und damit zwei wirklich
        # erlebte Schreibformen im Neuronennamen zusammenwerfen. Der eigene
        # Tokenizer hat bereits kleingeschrieben; ``lower`` bewahrt ß.
        return f"word:{token.lower()}"

    @staticmethod
    def _token(neuron_id: str) -> str:
        return neuron_id.removeprefix("word:")


def _profile_similarity(first: dict[str, float], second: dict[str, float]) -> float:
    shared = first.keys() & second.keys()
    if not shared:
        return 0.0
    dot = sum(first[key] * second[key] for key in shared)
    first_length = math.sqrt(sum(value * value for value in first.values()))
    second_length = math.sqrt(sum(value * value for value in second.values()))
    if first_length == 0.0 or second_length == 0.0:
        return 0.0
    return dot / (first_length * second_length)
