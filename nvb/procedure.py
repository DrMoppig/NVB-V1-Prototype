"""Induktion uebertragbarer Verfahren aus mehreren NVB-Erfahrungen.

Die Laufzeit prueft eine kleine Menge eigener mathematischer Hypothesen gegen
bereits geloeste Episoden. Nur Hypothesen, die mehrere unterschiedliche
Beispiele erklaeren und zur aktuellen Anfrage passen, duerfen einen
Prozedurkern aktivieren. Es gibt weder Gradienten noch ein Sprachmodell.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

from .brain import NVBBrain
from .evaluation import path_reliability
from .language import LanguageExperience, LanguageLearner, tokenize
from .material import MaterialArchive, MaterialKind, concept_signature

if TYPE_CHECKING:
    from .paging import NeuralPageStore


MINIMUM_PROCEDURE_RELIABILITY = 0.36


@dataclass(frozen=True, slots=True)
class ProcedureResult:
    answer: str | None
    confidence: float
    procedure_id: str | None
    operation: str
    template: tuple[str, ...]
    evidence_ids: tuple[int, ...]


@dataclass(slots=True)
class _Candidate:
    operation: str
    parameter: str
    answer: str
    template: tuple[str, ...]
    examples: list[tuple[int, str]]
    confidence: float


class ProcedureEngine:
    """Baut nur anfragebezogene Hypothesen mit begrenztem Arbeitsraum."""

    def __init__(
        self,
        brain: NVBBrain,
        archive: MaterialArchive,
        page_store: "NeuralPageStore | None" = None,
        *,
        minimum_evidence: int = 2,
        scan_limit: int = 4096,
    ) -> None:
        self.brain = brain
        self.archive = archive
        self.page_store = page_store
        self.minimum_evidence = minimum_evidence
        self.scan_limit = scan_limit

    def solve(self, request: str) -> ProcedureResult | None:
        surface_query = _procedure_tokens(request, lowercase=False)
        query = procedure_tokens(request)
        if len(query) < 2:
            return None

        stored = self._stored_candidates(query, surface_query)
        if stored:
            return self._finish(request, stored)

        extraction: dict[int, list[tuple[int, tuple[str, ...], str]]] = {}
        transformations: dict[
            tuple[str, str, int, tuple[str, ...]], list[tuple[int, str]]
        ] = {}
        numeric: dict[
            tuple[str, tuple[int, ...], tuple[str, ...]],
            list[tuple[int, tuple[int, ...]]],
        ] = {}

        for unit_id in self._learned_ids():
            try:
                unit = self.archive.read_unit_id(unit_id)
            except KeyError:
                continue
            if unit.kind != MaterialKind.TASK:
                continue
            observed = procedure_tokens(unit.text)
            expected_tokens = procedure_tokens(unit.expected)
            if len(observed) != len(query) or len(expected_tokens) != 1:
                continue
            expected = expected_tokens[0]
            self._collect_extraction(
                query, observed, expected, unit.unit_id, extraction
            )
            self._collect_transformations(
                query, observed, expected, unit.unit_id, transformations
            )
            self._collect_numeric(
                query, observed, expected, unit.unit_id, numeric
            )

        candidates = self._extraction_candidates(query, surface_query, extraction)
        candidates.extend(
            self._transformation_candidates(query, surface_query, transformations)
        )
        candidates.extend(self._numeric_candidates(query, numeric))
        return self._finish(request, candidates)

    def _finish(
        self, request: str, candidates: list[_Candidate]
    ) -> ProcedureResult | None:
        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                -item.confidence,
                -len(item.examples),
                item.operation,
                item.template,
            )
        )
        best = candidates[0]
        if best.operation == "ambiguous":
            return ProcedureResult(
                None,
                0.0,
                None,
                "ambiguous",
                best.template,
                tuple(unit_id for unit_id, _ in best.examples),
            )
        if (
            len(candidates) > 1
            and candidates[1].answer != best.answer
            and abs(candidates[1].confidence - best.confidence) < 0.025
        ):
            evidence_ids = tuple(
                dict.fromkeys(
                    unit_id
                    for candidate in candidates[:2]
                    for unit_id, _ in candidate.examples
                )
            )
            return ProcedureResult(
                None,
                0.0,
                None,
                "ambiguous",
                best.template,
                evidence_ids,
            )
        procedure_id = self._activate(request, best)
        reliability = path_reliability(self.brain, procedure_id)
        if reliability < MINIMUM_PROCEDURE_RELIABILITY:
            return ProcedureResult(
                None,
                reliability,
                procedure_id,
                "unreliable",
                best.template,
                tuple(unit_id for unit_id, _ in best.examples),
            )
        confidence = best.confidence * (0.7 + 0.6 * reliability)
        return ProcedureResult(
            best.answer,
            min(0.98, confidence),
            procedure_id,
            best.operation,
            best.template,
            tuple(unit_id for unit_id, _ in best.examples),
        )

    def _stored_candidates(
        self,
        query: tuple[str, ...],
        surface_query: tuple[str, ...],
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        for neuron in self.brain.neurons.values():
            if "procedure" not in neuron.labels:
                continue
            rule_label = next(
                (label for label in neuron.labels if label.startswith("procedure_rule:")),
                None,
            )
            if rule_label is None:
                continue
            try:
                _, operation, parameter_hex, template_hex = rule_label.split(":", 3)
                parameter = bytes.fromhex(parameter_hex).decode("utf-8")
                template = tuple(
                    bytes.fromhex(template_hex).decode("utf-8").split("\x00")
                )
            except (ValueError, UnicodeDecodeError):
                continue
            if len(template) != len(query):
                continue
            answer = _apply_stored_rule(
                operation, parameter, template, query, surface_query
            )
            if answer is None:
                continue
            evidence_label = next(
                (label for label in neuron.labels if label.startswith("evidence_ids:")),
                "evidence_ids:",
            )
            try:
                evidence_ids = tuple(
                    int(value)
                    for value in evidence_label.removeprefix("evidence_ids:").split(",")
                    if value
                )
            except ValueError:
                evidence_ids = ()
            count = max(self.minimum_evidence, len(evidence_ids))
            if operation == "extract":
                stable = sum(token not in {"*", "<out>"} for token in template)
                confidence = min(0.91, 0.61 + 0.04 * count + 0.015 * stable)
            elif operation in {"add", "subtract", "multiply", "maximum", "minimum"}:
                confidence = min(0.95, 0.72 + 0.07 * (count - 2))
            else:
                confidence = min(0.93, 0.68 + 0.06 * (count - 2))
            candidates.append(
                _Candidate(
                    operation,
                    parameter,
                    answer,
                    template,
                    [(unit_id, "") for unit_id in evidence_ids],
                    confidence,
                )
            )
        return candidates

    def _collect_extraction(
        self,
        query: tuple[str, ...],
        observed: tuple[str, ...],
        expected: str,
        unit_id: int,
        buckets: dict[int, list[tuple[int, tuple[str, ...], str]]],
    ) -> None:
        positions = [index for index, token in enumerate(observed) if token == expected]
        if len(positions) != 1:
            return
        slot = positions[0]
        matching_context = sum(
            observed[index] == query[index]
            for index in range(len(query))
            if index != slot
        )
        if matching_context:
            buckets.setdefault(slot, []).append((unit_id, observed, expected))

    def _extraction_candidates(
        self,
        query: tuple[str, ...],
        surface_query: tuple[str, ...],
        buckets: dict[int, list[tuple[int, tuple[str, ...], str]]],
    ) -> list[_Candidate]:
        result: list[_Candidate] = []
        for slot, raw_examples in buckets.items():
            examples: list[tuple[int, tuple[str, ...], str]] = []
            arguments: set[str] = set()
            for example in raw_examples:
                if example[2] not in arguments:
                    examples.append(example)
                    arguments.add(example[2])
            if len(examples) < self.minimum_evidence:
                continue
            stable: dict[int, str] = {}
            for index in range(len(query)):
                if index == slot:
                    continue
                values = {observed[index] for _, observed, _ in examples}
                if len(values) == 1:
                    stable[index] = next(iter(values))
            if not stable or any(query[index] != value for index, value in stable.items()):
                continue
            # Eine einzige stabile Instruktionsposition braucht mehr Evidenz als
            # ein spezifischeres Muster mit mehreren festen Begriffen.
            required = 3 if len(stable) == 1 else self.minimum_evidence
            if len(examples) < required:
                continue
            template = tuple(
                "<out>" if index == slot else stable.get(index, "*")
                for index in range(len(query))
            )
            confidence = min(
                0.91,
                0.61 + 0.04 * len(examples) + 0.015 * len(stable),
            )
            result.append(
                _Candidate(
                    "extract",
                    str(slot),
                    surface_query[slot],
                    template,
                    [(unit_id, expected) for unit_id, _, expected in examples],
                    confidence,
                )
            )
        return result

    def _collect_transformations(
        self,
        query: tuple[str, ...],
        observed: tuple[str, ...],
        expected: str,
        unit_id: int,
        buckets: dict[
            tuple[str, str, int, tuple[str, ...]], list[tuple[int, str]]
        ],
    ) -> None:
        if expected.isdecimal():
            return
        for slot, argument in enumerate(observed):
            if argument.isdecimal():
                continue
            template = tuple(
                "*" if index == slot else token
                for index, token in enumerate(observed)
            )
            if any(
                fixed != "*" and fixed != query[index]
                for index, fixed in enumerate(template)
            ):
                continue
            for operation, parameter in _text_relations(argument, expected):
                key = (operation, parameter, slot, template)
                bucket = buckets.setdefault(key, [])
                if argument not in {value for _, value in bucket}:
                    bucket.append((unit_id, argument))

    def _transformation_candidates(
        self,
        query: tuple[str, ...],
        surface_query: tuple[str, ...],
        buckets: dict[
            tuple[str, str, int, tuple[str, ...]], list[tuple[int, str]]
        ],
    ) -> list[_Candidate]:
        result: list[_Candidate] = []
        for (operation, parameter, slot, template), examples in buckets.items():
            if len(examples) < self.minimum_evidence:
                continue
            answer = _apply_text_relation(operation, surface_query[slot], parameter)
            if answer is None:
                continue
            confidence = min(0.93, 0.68 + 0.06 * (len(examples) - 2))
            result.append(
                _Candidate(
                    operation,
                    parameter,
                    answer,
                    template,
                    examples,
                    confidence,
                )
            )
        return result

    def _collect_numeric(
        self,
        query: tuple[str, ...],
        observed: tuple[str, ...],
        expected: str,
        unit_id: int,
        buckets: dict[
            tuple[str, tuple[int, ...], tuple[str, ...]],
            list[tuple[int, tuple[int, ...]]],
        ],
    ) -> None:
        if not expected.isdecimal():
            return
        positions = tuple(index for index, token in enumerate(observed) if token.isdecimal())
        query_positions = tuple(index for index, token in enumerate(query) if token.isdecimal())
        if len(positions) != 2 or positions != query_positions:
            return
        template = tuple(
            "#" if index in positions else token
            for index, token in enumerate(observed)
        )
        if any(
            fixed != "#" and fixed != query[index]
            for index, fixed in enumerate(template)
        ):
            return
        operands = tuple(int(observed[index]) for index in positions)
        expected_number = int(expected)
        for operation in _matching_numeric_operations(operands, expected_number):
            key = (operation, positions, template)
            bucket = buckets.setdefault(key, [])
            if operands not in {values for _, values in bucket}:
                bucket.append((unit_id, operands))

    def _numeric_candidates(
        self,
        query: tuple[str, ...],
        buckets: dict[
            tuple[str, tuple[int, ...], tuple[str, ...]],
            list[tuple[int, tuple[int, ...]]],
        ],
    ) -> list[_Candidate]:
        eligible = [
            (key, examples)
            for key, examples in buckets.items()
            if len(examples) >= self.minimum_evidence
        ]
        if not eligible:
            return []
        counts_by_shape: dict[tuple[tuple[int, ...], tuple[str, ...]], list[int]] = {}
        for (operation, positions, template), examples in eligible:
            counts_by_shape.setdefault((positions, template), []).append(len(examples))
        result: list[_Candidate] = []
        for (operation, positions, template), examples in eligible:
            counts = sorted(
                counts_by_shape[(positions, template)], reverse=True
            )
            # Zwei gleich stark bestaetigte, widersprechende Rechenregeln sind
            # absichtlich unentscheidbar.
            if len(counts) > 1 and counts[0] == counts[1]:
                if not any(
                    candidate.operation == "ambiguous"
                    and candidate.template == template
                    for candidate in result
                ):
                    result.append(
                        _Candidate(
                            "ambiguous",
                            "",
                            "",
                            template,
                            [
                                (unit_id, ",".join(map(str, values)))
                                for unit_id, values in examples
                            ],
                            0.99,
                        )
                    )
                continue
            operands = tuple(int(query[index]) for index in positions)
            answer = _apply_numeric(operation, operands)
            confidence = min(0.95, 0.72 + 0.07 * (len(examples) - 2))
            result.append(
                _Candidate(
                    operation,
                    "",
                    str(answer),
                    template,
                    [(unit_id, ",".join(map(str, values))) for unit_id, values in examples],
                    confidence,
                )
            )
        return result

    def _learned_ids(self) -> Iterable[int]:
        if self.page_store is not None:
            return self.page_store.unit_ids(limit=self.scan_limit)
        prefix = f"task:{self.archive.fingerprint:016x}:"
        result: list[int] = []
        for neuron_id, neuron in self.brain.neurons.items():
            if "task_episode" not in neuron.labels or not neuron_id.startswith(prefix):
                continue
            try:
                result.append(int(neuron_id[len(prefix) :]))
            except ValueError:
                continue
            if len(result) >= self.scan_limit:
                break
        return tuple(result)

    def _activate(self, request: str, candidate: _Candidate) -> str:
        identity = " ".join(
            (candidate.operation, candidate.parameter, *candidate.template)
        )
        signature = concept_signature("procedure " + identity)
        procedure_id = (
            f"procedure:{candidate.operation}:"
            f"{signature[0]:016x}{signature[1]:016x}"
        )
        learner = LanguageLearner(self.brain)
        learner.observe(LanguageExperience(request))
        if tokenize(candidate.answer):
            learner.observe(LanguageExperience(candidate.answer))
            answer_id = f"word:{tokenize(candidate.answer)[0].lower()}"
        else:
            answer_id = f"symbol:{candidate.answer}"
            if answer_id not in self.brain.neurons:
                self.brain.add_neuron(
                    answer_id, labels={"symbol", "procedure_output"}, memory_capacity=64
                )
        if procedure_id not in self.brain.neurons:
            self.brain.add_neuron(
                procedure_id,
                labels={"procedure", f"{candidate.operation}_procedure"},
                memory_capacity=96,
            )
        procedure = self.brain.neurons[procedure_id]
        rule_label = (
            "procedure_rule:"
            + candidate.operation
            + ":"
            + candidate.parameter.encode("utf-8").hex()
            + ":"
            + "\x00".join(candidate.template).encode("utf-8").hex()
        )
        procedure.labels = {
            label
            for label in procedure.labels
            if not label.startswith(("procedure_rule:", "evidence_ids:"))
        }
        procedure.labels.add(rule_label)
        procedure.labels.add(
            "evidence_ids:"
            + ",".join(str(unit_id) for unit_id, _ in candidate.examples)
        )
        for token in {token for token in candidate.template if token.isalpha()}:
            word_id = f"word:{token.lower()}"
            if word_id not in self.brain.neurons:
                continue
            key = (word_id, procedure_id)
            if key not in self.brain.connections:
                self.brain.connect(
                    word_id,
                    procedure_id,
                    weight=0.06,
                    learning_rate=0.01,
                )
            self.brain.connections[key].utility = min(
                2.0,
                self.brain.connections[key].utility
                + 0.02 * len(candidate.examples),
            )
        self.brain.step({procedure_id: 0.8, answer_id: 0.65})
        self.brain.step()
        return procedure_id


def procedure_tokens(text: str) -> tuple[str, ...]:
    """Eigener Verfahrens-Tokenizer, der auch ganze Zahlen bewahrt."""

    return _procedure_tokens(text, lowercase=True)


def _procedure_tokens(text: str, *, lowercase: bool) -> tuple[str, ...]:
    """Trennt Verfahrenstext und kann dabei die Schreibform erhalten."""

    normalized = unicodedata.normalize("NFKC", text)
    if lowercase:
        normalized = normalized.lower()
    tokens: list[str] = []
    current: list[str] = []
    current_kind = ""
    for character in normalized:
        kind = "number" if character.isdecimal() else "word" if character.isalpha() else ""
        if kind and kind == current_kind:
            current.append(character)
        else:
            if current:
                tokens.append("".join(current))
            current = [character] if kind else []
            current_kind = kind
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def _text_relations(argument: str, expected: str) -> tuple[tuple[str, str], ...]:
    relations: list[tuple[str, str]] = []
    if len(argument) > 1 and expected == argument[::-1] and expected != argument:
        relations.append(("reverse", ""))
    if expected.startswith(argument) and len(expected) > len(argument):
        relations.append(("append", expected[len(argument) :]))
    if expected.endswith(argument) and len(expected) > len(argument):
        relations.append(("prepend", expected[: -len(argument)]))
    if argument.startswith(expected) and len(argument) > len(expected):
        relations.append(("remove_end", argument[len(expected) :]))
    if argument.endswith(expected) and len(argument) > len(expected):
        relations.append(("remove_start", argument[: -len(expected)]))
    return tuple(relations)


def _apply_text_relation(operation: str, argument: str, parameter: str) -> str | None:
    if operation == "reverse":
        return argument[::-1]
    if operation == "append":
        return argument + parameter
    if operation == "prepend":
        return parameter + argument
    if operation == "remove_end" and argument.lower().endswith(parameter.lower()):
        return argument[: -len(parameter)]
    if operation == "remove_start" and argument.lower().startswith(parameter.lower()):
        return argument[len(parameter) :]
    return None


def _matching_numeric_operations(
    operands: tuple[int, ...], expected: int
) -> tuple[str, ...]:
    return tuple(
        operation
        for operation in ("add", "subtract", "multiply", "maximum", "minimum")
        if _apply_numeric(operation, operands) == expected
    )


def _apply_numeric(operation: str, operands: tuple[int, ...]) -> int:
    first, second = operands
    if operation == "add":
        return first + second
    if operation == "subtract":
        return first - second
    if operation == "multiply":
        return first * second
    if operation == "maximum":
        return max(first, second)
    if operation == "minimum":
        return min(first, second)
    raise ValueError(f"Unbekannte numerische Operation: {operation}")


def _apply_stored_rule(
    operation: str,
    parameter: str,
    template: tuple[str, ...],
    query: tuple[str, ...],
    surface_query: tuple[str, ...],
) -> str | None:
    if operation == "extract":
        if template.count("<out>") != 1:
            return None
        if any(
            fixed not in {"*", "<out>"} and fixed != query[index]
            for index, fixed in enumerate(template)
        ):
            return None
        return surface_query[template.index("<out>")]
    if operation in {"reverse", "append", "prepend", "remove_end", "remove_start"}:
        if template.count("*") != 1:
            return None
        if any(
            fixed != "*" and fixed != query[index]
            for index, fixed in enumerate(template)
        ):
            return None
        return _apply_text_relation(
            operation, surface_query[template.index("*")], parameter
        )
    if operation in {"add", "subtract", "multiply", "maximum", "minimum"}:
        positions = tuple(index for index, token in enumerate(template) if token == "#")
        if len(positions) != 2:
            return None
        if any(
            fixed != "#" and fixed != query[index]
            for index, fixed in enumerate(template)
        ) or any(not query[index].isdecimal() for index in positions):
            return None
        return str(_apply_numeric(operation, tuple(int(query[index]) for index in positions)))
    return None
