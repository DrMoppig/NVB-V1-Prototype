"""Eigene semantische Faktenbildung und kompositionale Satzantworten.

Die Stufe ist bewusst klein und nachvollziehbar: Sie erkennt wenige explizite
deutsche/englische Kopula- und Vergleichsformen, erzeugt daraus einzelne
Faktenneuronen und setzt Antworten erst bei einer Anfrage aus diesen Fakten
zusammen. Es gibt keinen externen Parser und kein Sprachmodell.
"""

from __future__ import annotations

from dataclasses import dataclass

from .brain import NVBBrain
from .evaluation import path_reliability
from .language import tokenize


_COPULAS = {"ist", "sind", "is", "are"}
_AND = {"und", "and"}
_COMPARATORS = {"als", "than"}
_CONTRASTS = {"trotzdem", "jedoch", "aber", "however", "but"}
_BOTH = {"beide", "beides", "both"}
_ARTICLES = {
    "ein", "eine", "einer", "einem", "einen", "der", "die", "das",
    "a", "an", "the",
}


@dataclass(frozen=True, slots=True)
class SemanticFact:
    node_id: str
    relation: str
    subject: str
    object: str
    qualifier: str = ""


@dataclass(frozen=True, slots=True)
class SemanticLearning:
    facts: tuple[SemanticFact, ...]
    discourse_nodes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SemanticAnswer:
    answer: str
    confidence: float
    path_id: str
    fact_ids: tuple[str, ...]
    reason: str


class SemanticMemory:
    """Speichert Bedeutung als einzelne, lokal verbundene Graphknoten."""

    def __init__(self, brain: NVBBrain) -> None:
        self.brain = brain

    def observe(self, statement: str) -> SemanticLearning:
        tokens = tokenize(statement)
        if not tokens:
            return SemanticLearning((), ())
        clauses, connectors = _split_clauses(tokens)
        learned_groups: list[list[SemanticFact]] = []
        previous_entities: tuple[str, ...] = ()
        for clause in clauses:
            facts, entities = self._interpret_clause(clause, previous_entities)
            stored = [self._store_fact(fact) for fact in facts]
            learned_groups.append(stored)
            if entities:
                previous_entities = entities

        discourse_nodes: list[str] = []
        for index, connector in enumerate(connectors):
            if connector not in _CONTRASTS or index + 1 >= len(learned_groups):
                continue
            before = learned_groups[index]
            after = learned_groups[index + 1]
            if before and after:
                discourse_nodes.append(self._store_contrast(before, after))
        facts = tuple(fact for group in learned_groups for fact in group)
        return SemanticLearning(facts, tuple(discourse_nodes))

    def answer(self, request: str) -> SemanticAnswer | None:
        tokens = tokenize(request)
        if not tokens:
            return None
        entities = tuple(
            dict.fromkeys(token for token in tokens if f"entity:{token}" in self.brain.neurons)
        )
        asks_common = any(token in {"gemeinsam", "gemeinsamkeit", "common"} for token in tokens)
        asks_about = any(token in {"über", "ueber", "about"} for token in tokens)
        if len(entities) >= 2 and (asks_common or asks_about):
            return self._answer_pair(entities[0], entities[1])

        comparison = self._comparison_query(tokens)
        if comparison is not None:
            subject, prop, other = comparison
            matches = [
                fact
                for fact in self.facts()
                if fact.relation == "more_than"
                and fact.subject == subject
                and fact.object == other
                and fact.qualifier == prop
            ]
            if matches:
                sentence = (
                    f"Ja. {_surface(subject)} ist {_comparative(prop)} als "
                    f"{_surface(other)}."
                )
                return self._make_answer("comparison", sentence, matches)

        if len(entities) == 1 and any(
            token in {"was", "what", "weißt", "weisst", "know", "über", "about"}
            for token in tokens
        ):
            return self._answer_entity(entities[0])

        if len(entities) == 1 and tokens[0] in {"ist", "is", "sind", "are"}:
            return self._answer_confirmation(entities[0], tokens)
        return None

    def facts(self) -> tuple[SemanticFact, ...]:
        result: list[SemanticFact] = []
        for neuron_id, neuron in self.brain.neurons.items():
            label = next(
                (value for value in neuron.labels if value.startswith("semantic_fact:")),
                None,
            )
            if label is None:
                continue
            try:
                _, relation, subject_hex, object_hex, qualifier_hex = label.split(":", 4)
                result.append(
                    SemanticFact(
                        neuron_id,
                        relation,
                        _decode(subject_hex),
                        _decode(object_hex),
                        _decode(qualifier_hex),
                    )
                )
            except (ValueError, UnicodeDecodeError):
                continue
        result.sort(key=lambda fact: fact.node_id)
        return tuple(result)

    def _interpret_clause(
        self,
        tokens: tuple[str, ...],
        previous_entities: tuple[str, ...],
    ) -> tuple[list[SemanticFact], tuple[str, ...]]:
        copula_index = next(
            (index for index, token in enumerate(tokens) if token in _COPULAS),
            -1,
        )
        if copula_index < 0:
            return [], ()
        left = tokens[:copula_index]
        right = tokens[copula_index + 1 :]
        if not left and right and right[0] in _BOTH:
            subjects = previous_entities
            right = right[1:]
        else:
            subjects = _subjects(left)
        if not subjects or not right:
            return [], ()

        comparator_index = next(
            (index for index, token in enumerate(right) if token in _COMPARATORS),
            -1,
        )
        if comparator_index > 0 and comparator_index + 1 < len(right):
            prop = _base_comparative(right[comparator_index - 1])
            other = _entity_from(right[comparator_index + 1 :])
            if prop and other:
                entities = tuple(dict.fromkeys((*subjects, other)))
                return [
                    SemanticFact("", "more_than", subjects[0], other, prop)
                ], entities

        article_present = bool(right and right[0] in _ARTICLES)
        predicate = tuple(token for token in right if token not in _ARTICLES | _BOTH)
        if not predicate:
            return [], subjects
        facts: list[SemanticFact] = []
        if len(predicate) >= 2:
            category = _base_category(predicate[-1])
            properties = tuple(_base_adjective(token) for token in predicate[:-1])
            for subject in subjects:
                facts.extend(
                    SemanticFact("", "has_property", subject, prop)
                    for prop in properties
                    if prop
                )
                facts.append(SemanticFact("", "is_a", subject, category))
        elif article_present:
            category = _base_category(predicate[0])
            facts.extend(
                SemanticFact("", "is_a", subject, category) for subject in subjects
            )
        else:
            prop = _base_adjective(predicate[0])
            facts.extend(
                SemanticFact("", "has_property", subject, prop) for subject in subjects
            )
        return facts, subjects

    def _store_fact(self, fact: SemanticFact) -> SemanticFact:
        identity = "\x00".join((fact.relation, fact.subject, fact.object, fact.qualifier))
        low, high = _identity_signature(identity)
        node_id = f"semantic:fact:{low:016x}{high:016x}"
        label = ":".join(
            (
                "semantic_fact",
                fact.relation,
                _encode(fact.subject),
                _encode(fact.object),
                _encode(fact.qualifier),
            )
        )
        if node_id not in self.brain.neurons:
            self.brain.add_neuron(
                node_id,
                labels={"semantic", "semantic_fact", label, f"relation:{fact.relation}"},
                memory_capacity=128,
            )
        subject_id = self._ensure_concept("entity", fact.subject)
        if fact.relation == "is_a":
            object_id = self._ensure_concept("category", fact.object)
        elif fact.relation == "has_property":
            object_id = self._ensure_concept("property", fact.object)
        else:
            object_id = self._ensure_concept("entity", fact.object)
            self._connect(node_id, self._ensure_concept("property", fact.qualifier))
        self._connect(subject_id, node_id)
        self._connect(node_id, object_id)
        self.brain.step({subject_id: 0.7, node_id: 0.85, object_id: 0.65})
        self.brain.step()
        return SemanticFact(node_id, fact.relation, fact.subject, fact.object, fact.qualifier)

    def _store_contrast(
        self,
        before: list[SemanticFact],
        after: list[SemanticFact],
    ) -> str:
        identity = "contrast\x00" + "\x00".join(
            sorted(fact.node_id for fact in (*before, *after))
        )
        low, high = _identity_signature(identity)
        node_id = f"semantic:contrast:{low:016x}{high:016x}"
        if node_id not in self.brain.neurons:
            self.brain.add_neuron(
                node_id,
                labels={"semantic", "semantic_discourse", "contrast"},
                memory_capacity=96,
            )
        for fact in before:
            self._connect(fact.node_id, node_id)
        for fact in after:
            self._connect(node_id, fact.node_id)
        self.brain.step({node_id: 0.8})
        self.brain.step()
        return node_id

    def _ensure_concept(self, kind: str, value: str) -> str:
        node_id = f"{kind}:{value}"
        if node_id not in self.brain.neurons:
            self.brain.add_neuron(
                node_id,
                labels={"semantic", "semantic_concept", kind},
                memory_capacity=96,
            )
        return node_id

    def _connect(self, source: str, target: str) -> None:
        key = (source, target)
        if key not in self.brain.connections:
            self.brain.connect(
                source, target, weight=0.07, delay=1, learning_rate=0.01
            )
        self.brain.connections[key].utility = min(
            3.0, self.brain.connections[key].utility + 0.08
        )

    def _answer_pair(self, first: str, second: str) -> SemanticAnswer | None:
        facts = self.facts()
        first_props = {
            fact.object: fact for fact in facts
            if fact.subject == first and fact.relation == "has_property"
        }
        second_props = {
            fact.object: fact for fact in facts
            if fact.subject == second and fact.relation == "has_property"
        }
        first_categories = {
            fact.object: fact for fact in facts
            if fact.subject == first and fact.relation == "is_a"
        }
        second_categories = {
            fact.object: fact for fact in facts
            if fact.subject == second and fact.relation == "is_a"
        }
        common_props = sorted(first_props.keys() & second_props.keys())
        common_categories = sorted(first_categories.keys() & second_categories.keys())
        used: list[SemanticFact] = []
        parts: list[str] = []
        names = f"{_surface(first)} und {_surface(second)}"
        if common_props and common_categories:
            prop_text = " und ".join(common_props)
            category_text = " und ".join(_surface(value) for value in common_categories)
            parts.append(
                f"{names} sind {prop_text} und gehören beide zur Kategorie {category_text}."
            )
        elif common_props:
            parts.append(f"{names} sind beide {' und '.join(common_props)}.")
        elif common_categories:
            parts.append(
                f"{names} gehören beide zur Kategorie "
                + " und ".join(_surface(value) for value in common_categories)
                + "."
            )
        for value in common_props:
            used.extend((first_props[value], second_props[value]))
        for value in common_categories:
            used.extend((first_categories[value], second_categories[value]))
        comparisons = [
            fact for fact in facts
            if fact.relation == "more_than"
            and {fact.subject, fact.object} == {first, second}
        ]
        for fact in comparisons:
            parts.append(
                f"{_surface(fact.subject)} ist {_comparative(fact.qualifier)} als "
                f"{_surface(fact.object)}."
            )
            used.append(fact)
        if not parts:
            return None
        return self._make_answer("pair", " ".join(parts), used)

    def _answer_entity(self, entity: str) -> SemanticAnswer | None:
        facts = self.facts()
        properties = [
            fact for fact in facts
            if fact.subject == entity and fact.relation == "has_property"
        ]
        categories = [
            fact for fact in facts if fact.subject == entity and fact.relation == "is_a"
        ]
        comparisons = [
            fact for fact in facts
            if fact.subject == entity and fact.relation == "more_than"
        ]
        parts: list[str] = []
        name = _surface(entity)
        if properties:
            parts.append(f"{name} ist {' und '.join(sorted({f.object for f in properties}))}.")
        if categories:
            parts.append(
                f"{name} gehört zur Kategorie "
                + " und ".join(_surface(value) for value in sorted({f.object for f in categories}))
                + "."
            )
        for fact in comparisons:
            parts.append(
                f"{name} ist {_comparative(fact.qualifier)} als {_surface(fact.object)}."
            )
        used = [*properties, *categories, *comparisons]
        if not used:
            return None
        return self._make_answer("entity", " ".join(parts), used)

    def _answer_confirmation(
        self, entity: str, tokens: tuple[str, ...]
    ) -> SemanticAnswer | None:
        facts = [fact for fact in self.facts() if fact.subject == entity]
        requested = set(tokens)
        matches = [
            fact
            for fact in facts
            if fact.object in requested and fact.relation in {"is_a", "has_property"}
        ]
        if not matches:
            return None
        fact = matches[0]
        if fact.relation == "is_a":
            sentence = f"Ja. {_surface(entity)} gehört zur Kategorie {_surface(fact.object)}."
        else:
            sentence = f"Ja. {_surface(entity)} ist {fact.object}."
        return self._make_answer("confirmation", sentence, matches)

    def _comparison_query(
        self, tokens: tuple[str, ...]
    ) -> tuple[str, str, str] | None:
        comparator = next(
            (index for index, token in enumerate(tokens) if token in _COMPARATORS),
            -1,
        )
        if comparator < 3 or comparator + 1 >= len(tokens):
            return None
        if tokens[0] not in _COPULAS:
            return None
        return tokens[1], _base_comparative(tokens[comparator - 1]), tokens[comparator + 1]

    def _make_answer(
        self,
        kind: str,
        sentence: str,
        facts: list[SemanticFact],
    ) -> SemanticAnswer:
        unique = list({fact.node_id: fact for fact in facts}.values())
        identity = kind + "\x00" + "\x00".join(sorted(fact.node_id for fact in unique))
        low, high = _identity_signature(identity)
        path_id = f"semantic:conclusion:{low:016x}{high:016x}"
        if path_id not in self.brain.neurons:
            self.brain.add_neuron(
                path_id,
                labels={"semantic", "semantic_conclusion", f"conclusion:{kind}"},
                memory_capacity=96,
            )
        for fact in unique:
            self._connect(fact.node_id, path_id)
        self.brain.step({path_id: 0.8})
        self.brain.step()
        reliability = path_reliability(self.brain, path_id)
        confidence = min(0.94, (0.62 + 0.04 * len(unique)) * (0.75 + 0.5 * reliability))
        contrast = any(
            "semantic_discourse" in neuron.labels and "contrast" in neuron.labels
            for neuron in self.brain.neurons.values()
        )
        reason = f"Komposition aus {len(unique)} semantischen Fakten"
        if contrast:
            reason += " und einer gelernten Kontrastbeziehung"
        return SemanticAnswer(
            sentence,
            confidence,
            path_id,
            tuple(fact.node_id for fact in unique),
            reason + ".",
        )


def _split_clauses(
    tokens: tuple[str, ...]
) -> tuple[list[tuple[str, ...]], list[str]]:
    clauses: list[tuple[str, ...]] = []
    connectors: list[str] = []
    start = 0
    for index, token in enumerate(tokens):
        if token not in _CONTRASTS:
            continue
        if index > start:
            clauses.append(tokens[start:index])
        connectors.append(token)
        start = index + 1
    if start < len(tokens):
        clauses.append(tokens[start:])
    return clauses, connectors


def _subjects(tokens: tuple[str, ...]) -> tuple[str, ...]:
    chunks: list[list[str]] = [[]]
    for token in tokens:
        if token in _AND:
            chunks.append([])
        elif token not in _ARTICLES:
            chunks[-1].append(token)
    return tuple(chunk[-1] for chunk in chunks if chunk)


def _entity_from(tokens: tuple[str, ...]) -> str:
    values = [token for token in tokens if token not in _ARTICLES]
    return values[-1] if values else ""


def _base_comparative(token: str) -> str:
    if token.endswith("er") and len(token) > 3:
        return token[:-2]
    return token


def _base_adjective(token: str) -> str:
    for ending in ("em", "en", "er", "es", "e"):
        if token.endswith(ending) and len(token) > len(ending) + 2:
            return token[: -len(ending)]
    return token


def _base_category(token: str) -> str:
    if token.endswith("e") and len(token) > 4:
        return token[:-1]
    if token.endswith("s") and len(token) > 4:
        return token[:-1]
    return token


def _comparative(property_name: str) -> str:
    return property_name + "er"


def _surface(value: str) -> str:
    return value[:1].upper() + value[1:]


def _encode(value: str) -> str:
    return value.encode("utf-8").hex()


def _decode(value: str) -> str:
    return bytes.fromhex(value).decode("utf-8") if value else ""


def _identity_signature(value: str) -> tuple[int, int]:
    """Reihenfolgeerhaltende eigene 128-Bit-Identität für semantische Knoten."""

    raw = value.encode("utf-8")
    low = 0xCBF29CE484222325
    high = 0x84222325CBF29CE4
    for index, byte in enumerate(raw):
        low ^= byte
        low = (low * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        high ^= (byte + index * 17) & 0xFF
        high = (high * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return low, high
