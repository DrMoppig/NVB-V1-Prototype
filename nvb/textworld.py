"""Eigene textbasierte Objektwelt fuer domänenuebergreifendes NVB-Lernen.

Die Umgebung erzeugt unbekannt benannte Objekte mit neutral beschriebenen
Eigenschaften. Eine deutsche oder englische Anweisung verlangt, zwei davon in
eine Relation zu setzen. Der Adapter liefert Wahrnehmung und Aktionskandidaten,
aber weder die richtige Handlung noch eine Bewertungsregel an den Agenten.

Training und Test unterscheiden sich in Seeds, Kunstwoertern, Satzschablonen
und Eigenschaftspaaren. Dadurch kann ein Erfolg nicht aus einem gespeicherten
vollstaendigen Auftrag stammen, sondern muss bekannte Einzelzusammenhaenge in
einer neuen Kombination verwenden.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Sequence

from .brain import BrainConfig, NVBBrain
from .experience import (
    DeliberationTrace,
    ExperienceAgent,
    ExperienceConfig,
    ExperienceOutcome,
)
from .language import tokenize
from .study import SeedLedger


TEXT_SUITE_ID = "text-relations-v2"
TEXT_ENVIRONMENT_ID = "NVB-TextRelations-v2"

SOURCE_CONCEPTS = ("cold", "warm", "soft", "hard")
TARGET_CONCEPTS = ("drink", "food", "tool", "toy")

_SURFACE = {
    "de": {
        "cold": "kalte",
        "warm": "warme",
        "soft": "weiche",
        "hard": "harte",
        "drink": "getränk",
        "food": "essen",
        "tool": "werkzeug",
        "toy": "spielzeug",
    },
    "en": {
        "cold": "cold",
        "warm": "warm",
        "soft": "soft",
        "hard": "hard",
        "drink": "drink",
        "food": "food",
        "tool": "tool",
        "toy": "toy",
    },
}

# Jeder Einzelbegriff erscheint in beiden Mengen, aber kein Begriffspaar in
# beiden. Der Test misst damit neue Zusammensetzung statt Satzwiedererkennung.
TRAIN_CONCEPT_PAIRS = tuple(
    (source, target)
    for source_index, source in enumerate(SOURCE_CONCEPTS)
    for target_index, target in enumerate(TARGET_CONCEPTS)
    if (source_index + target_index) % 2 == 0
)
TEST_CONCEPT_PAIRS = tuple(
    (source, target)
    for source_index, source in enumerate(SOURCE_CONCEPTS)
    for target_index, target in enumerate(TARGET_CONCEPTS)
    if (source_index + target_index) % 2 == 1
)

ACTION_PAIRS = tuple(
    (source, target)
    for source in range(1, 4)
    for target in range(1, 4)
    if source != target
)
SOURCE_ACTIONS = tuple(f"select-source-{slot}" for slot in range(1, 4))
TARGET_ACTIONS = tuple(f"select-target-{slot}" for slot in range(1, 4))
ACTIONS = SOURCE_ACTIONS + TARGET_ACTIONS


@dataclass(frozen=True, slots=True)
class TextTask:
    seed: int
    language: str
    instruction: str
    source_concept: str
    target_concept: str
    source_slot: int
    target_slot: int
    correct_actions: tuple[str, str]
    names: tuple[str, str, str]
    source_traits: tuple[str, str, str]
    target_traits: tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class TextEpisodeResult:
    phase: str
    seed: int
    instruction: str
    expected_action: str
    actual_action: str
    success: bool
    confidence: float
    thought: DeliberationTrace


@dataclass(frozen=True, slots=True)
class TextTrainConfig:
    seed: int = 211
    lesson_seeds: int = 32
    lesson_repetitions: int = 4
    reduced_episodes: int = 128
    autonomous_episodes: int = 400
    mastery_ratio: float = 0.75
    mastery_window: int = 100
    recall_limit: int = 128
    max_paths: int = 60000
    speed_mode: bool = False


@dataclass(frozen=True, slots=True)
class TextTestConfig:
    seed: int = 877
    episodes: int = 240
    recall_limit: int = 128
    max_paths: int = 60000
    speed_mode: bool = False


@dataclass(frozen=True, slots=True)
class TextTrainResult:
    lesson: tuple[TextEpisodeResult, ...]
    reduced: tuple[TextEpisodeResult, ...]
    autonomous: tuple[TextEpisodeResult, ...]
    mastered: bool


@dataclass(frozen=True, slots=True)
class TextTestResult:
    episodes: tuple[TextEpisodeResult, ...]
    model_unchanged: bool


class TextRelationEnvironment:
    """Ein zweistufiger, vollständig deterministischer Erfahrungsraum.

    Der Agent muss erst das durch ein Merkmal bezeichnete Quellobjekt und
    danach das Bezugsobjekt wählen. Die Zerlegung ist Teil der Umweltphysik,
    nicht die Lösung: Welcher Kandidat jeweils passt, wird nie verraten und
    muss aus beobachteten Handlungsfolgen gelernt werden.
    """

    def __init__(
        self,
        seed: int,
        *,
        concept_split: Literal["train", "test"],
        assistance: Literal["full", "reduced", "none"] = "none",
    ) -> None:
        self.seed = int(seed)
        self.concept_split = concept_split
        self.assistance = assistance
        self.task = _make_task(self.seed, concept_split)
        self._stage: Literal["source", "target"] = "source"
        self._selected_source: int | None = None
        self._actions = self._candidate_actions()
        self._observation = self._translate()
        self._finished = False

    def reset(self) -> object:
        self.task = _make_task(self.seed, self.concept_split)
        self._stage = "source"
        self._selected_source = None
        self._actions = self._candidate_actions()
        self._observation = self._translate()
        self._finished = False
        return self._observation

    def available_actions(self) -> Sequence[str]:
        return self._actions

    def act(self, action: str) -> ExperienceOutcome:
        if self._finished:
            raise RuntimeError("Die Textwelt-Episode ist bereits beendet")
        if action not in self._actions:
            raise ValueError(f"Nicht angebotene Texthandlung: {action}")
        expected = self._expected_action()
        success = action == expected
        if self._stage == "source" and success:
            self._selected_source = _selection_slot(action)
            self._stage = "target"
            self._actions = self._candidate_actions()
            following = self._translate()
            following["action-feedback"] = {
                "action": action,
                "effect": "succeeded",
                "changed": True,
            }
            following["result"] = "source-selected"
            self._observation = following
            return ExperienceOutcome(following, 0.35, False, "source-correct")

        self._finished = True
        following = dict(self._observation)
        following["action-feedback"] = {
            "action": action,
            "effect": "succeeded" if success else "failed",
            "changed": success,
        }
        following["result"] = "goal-satisfied" if success else "goal-violated"
        return ExperienceOutcome(
            following,
            1.0 if success else -1.0,
            True,
            "relation-correct" if success else "selection-wrong",
        )

    def _candidate_actions(self) -> tuple[str, ...]:
        candidates = SOURCE_ACTIONS if self._stage == "source" else tuple(
            action
            for action in TARGET_ACTIONS
            if _selection_slot(action) != self.task.source_slot
        )
        if self.assistance != "full" or len(candidates) <= 2:
            return candidates
        wanted = 2
        correct = self._expected_action()
        correct_index = candidates.index(correct)
        selected = {correct}
        offset = 1
        while len(selected) < wanted:
            index = (correct_index + offset + _mix(self.seed + offset)) % len(candidates)
            selected.add(candidates[index])
            offset += 1
        # Eine stabile Sortierung verhindert, dass die Position in der Liste
        # einen versteckten Hinweis auf die richtige Handlung darstellt.
        return tuple(sorted(selected))

    def _expected_action(self) -> str:
        return self.task.correct_actions[0 if self._stage == "source" else 1]

    def _translate(self) -> dict[str, object]:
        task = self.task
        source_word = _SURFACE[task.language][task.source_concept]
        target_word = _SURFACE[task.language][task.target_concept]
        objects = {
            f"slot-{slot}": {
                "name": task.names[slot - 1],
                "traits": {
                    "source-family": task.source_traits[slot - 1],
                    "target-family": task.target_traits[slot - 1],
                },
            }
            for slot in range(1, 4)
        }
        cues: dict[str, dict[str, str]] = {}
        for action in self._actions:
            slot = _selection_slot(action)
            cue: dict[str, str] = {
                "kind": "select-object-role",
                "relation": "next-to",
                "language": task.language,
                "decision-stage": self._stage,
            }
            if self._stage == "source":
                cue["request-word"] = source_word
                cue["candidate-primary"] = task.source_traits[slot - 1]
                cue["candidate-secondary"] = task.target_traits[slot - 1]
            else:
                cue["request-word"] = target_word
                cue["candidate-primary"] = task.target_traits[slot - 1]
                cue["candidate-secondary"] = task.source_traits[slot - 1]
            if self.assistance == "full":
                cue["grounded-request"] = (
                    task.source_concept
                    if self._stage == "source"
                    else task.target_concept
                )
            elif self.assistance == "reduced":
                if _mix(task.seed + (0 if self._stage == "source" else 1)) % 2:
                    cue["grounded-request"] = (
                        task.source_concept
                        if self._stage == "source"
                        else task.target_concept
                    )
            cues[action] = cue
        return {
            "domain": "text-object-relations",
            "instruction": tuple(tokenize(task.instruction)),
            "language": task.language,
            "decision-stage": self._stage,
            "selected-source": (
                f"slot-{self._selected_source}"
                if self._selected_source is not None
                else "none"
            ),
            "objects": objects,
            "action-cues": cues,
            "assistance": self.assistance,
            "action-feedback": {
                "action": "none",
                "effect": "none",
                "changed": False,
            },
        }


class TextWorldTrainer:
    def __init__(
        self,
        state_path: str | Path,
        log_path: str | Path,
        ledger_path: str | Path,
        config: TextTrainConfig,
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        _validate_train(config)
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.ledger_path = Path(ledger_path)
        self.config = config
        self.emit = emit or (lambda line: print(line, flush=True))

        if self.state_path.exists():
            self.brain = NVBBrain.load(self.state_path)
            if _has_text_training(self.brain) and not self.ledger_path.exists():
                raise FileNotFoundError(
                    "Zum bereits texttrainierten NVB fehlt das Seed-Ledger"
                )
        else:
            self.brain = NVBBrain(
                BrainConfig(
                    seed=config.seed,
                    structural_interval=0,
                    max_neurons=180000,
                    max_connections_per_neuron=256,
                    enable_neurogenesis=False,
                )
            )
        self.ledger = SeedLedger(self.ledger_path)
        self.agent = _agent(self.brain, config)

    def run(self) -> TextTrainResult:
        lesson: list[TextEpisodeResult] = []
        reduced: list[TextEpisodeResult] = []
        autonomous: list[TextEpisodeResult] = []
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", buffering=1) as log:
            self._line(log, "=" * 78)
            self._line(log, "NVB TEXT WORLD TRAIN 1")
            self._line(log, f"START | {datetime.now().astimezone().isoformat()}")
            self._line(
                log,
                "CONFIG | split=train-combinations | test-combinations=forbidden"
                " | unknown-names=1 | languages=de,en",
            )
            if not self._phase_done("lesson"):
                seeds = self.ledger.allocate(
                    suite_id=TEXT_SUITE_ID,
                    phase="lesson",
                    level=0,
                    environment_id=TEXT_ENVIRONMENT_ID,
                    count=self.config.lesson_seeds,
                    base_seed=self.config.seed,
                )
                self._line(
                    log,
                    f"PHASE | lesson | fixed_seeds={len(seeds)}"
                    f" | repetitions={self.config.lesson_repetitions}"
                    " | assistance=full",
                )
                for seed in seeds:
                    for _ in range(self.config.lesson_repetitions):
                        lesson.append(self._episode(log, "lesson", seed, "full"))
                self._mark_phase("lesson")
                self.brain.save(self.state_path)
            else:
                self._line(log, "PHASE-SKIPPED | phase=lesson | reason=already-shown")

            if not self._phase_done("reduced"):
                reduced.extend(
                    self._new_seed_phase(
                        log,
                        "reduced",
                        self.config.reduced_episodes,
                        "reduced",
                    )
                )
                self._mark_phase("reduced")
                self.brain.save(self.state_path)
            else:
                self._line(log, "PHASE-SKIPPED | phase=reduced | reason=already-faded")

            autonomous.extend(
                self._new_seed_phase(
                    log,
                    "autonomous",
                    self.config.autonomous_episodes,
                    "none",
                )
            )
            successes = sum(item.success for item in autonomous)
            window_size = min(self.config.mastery_window, len(autonomous))
            recent = autonomous[-window_size:]
            recent_successes = sum(item.success for item in recent)
            required = math.ceil(window_size * self.config.mastery_ratio)
            mastered = recent_successes >= required
            if mastered:
                self._mark_phase("mastered")
            self.brain.save(self.state_path)
            self._line(
                log,
                f"TRAIN-SUMMARY | autonomous_success={successes}/{len(autonomous)}"
                f" | recent_success={recent_successes}/{window_size}"
                f" | recent_required={required} | mastered={int(mastered)}"
                " | model_saved=1",
            )
            self._line(log, f"END | {datetime.now().astimezone().isoformat()}")
        return TextTrainResult(tuple(lesson), tuple(reduced), tuple(autonomous), mastered)

    def _new_seed_phase(
        self,
        log,
        phase: Literal["reduced", "autonomous"],
        count: int,
        assistance: Literal["reduced", "none"],
    ) -> list[TextEpisodeResult]:
        seeds = self.ledger.allocate(
            suite_id=TEXT_SUITE_ID,
            phase=phase,
            level=0,
            environment_id=TEXT_ENVIRONMENT_ID,
            count=count,
            base_seed=self.config.seed,
        )
        self._line(
            log,
            f"PHASE | {phase} | episodes={count} | seeds=new"
            f" | assistance={assistance}",
        )
        return [self._episode(log, phase, seed, assistance) for seed in seeds]

    def _episode(
        self,
        log,
        phase: str,
        seed: int,
        assistance: Literal["full", "reduced", "none"],
    ) -> TextEpisodeResult:
        environment = TextRelationEnvironment(
            seed, concept_split="train", assistance=assistance
        )
        report = self.agent.run_episode(
            environment, max_steps=2, explore=True, learn=True
        )
        result = _episode_result(phase, environment, report)
        self._episode_line(log, result)
        return result

    def _phase_done(self, phase: str) -> bool:
        return _phase_marker(phase) in self.brain.neurons

    def _mark_phase(self, phase: str) -> None:
        marker = _phase_marker(phase)
        if marker not in self.brain.neurons:
            self.brain.add_neuron(
                marker,
                labels={"study", "text_world", "phase_complete", phase},
            )

    def _episode_line(self, log, result: TextEpisodeResult) -> None:
        self._line(
            log,
            f"EPISODE | phase={result.phase} | seed={result.seed}"
            f" | language={_make_task(result.seed, 'train').language}"
            f" | success={int(result.success)} | expected={result.expected_action}"
            f" | actual={result.actual_action} | confidence={result.confidence:.6f}"
            f" | instruction={result.instruction}",
        )

    def _line(self, log, line: str) -> None:
        log.write(line + "\n")
        self.emit(line)


class TextWorldTester:
    def __init__(
        self,
        state_path: str | Path,
        log_path: str | Path,
        ledger_path: str | Path,
        config: TextTestConfig,
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        _validate_test(config)
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.ledger_path = Path(ledger_path)
        self.config = config
        self.emit = emit or (lambda line: print(line, flush=True))
        if not self.state_path.exists():
            raise FileNotFoundError(f"Kein NVB-Zustand vorhanden: {self.state_path}")
        if not self.ledger_path.exists():
            raise FileNotFoundError(f"Kein Textwelt-Seed-Ledger: {self.ledger_path}")
        self.ledger = SeedLedger(self.ledger_path)
        if not any(
            record.suite_id == TEXT_SUITE_ID
            and record.phase in {"lesson", "reduced", "autonomous"}
            for record in self.ledger.records
        ):
            raise ValueError("Das Ledger enthält kein Textwelt-Training")

    def run(self) -> TextTestResult:
        before = _file_hash(self.state_path)
        brain = NVBBrain.load(self.state_path)
        agent = _agent(brain, self.config)
        seeds = self.ledger.allocate(
            suite_id=TEXT_SUITE_ID,
            phase="test",
            level=0,
            environment_id=TEXT_ENVIRONMENT_ID,
            count=self.config.episodes,
            base_seed=self.config.seed,
        )
        results: list[TextEpisodeResult] = []
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", buffering=1) as log:
            self._line(log, "=" * 78)
            self._line(log, "NVB TEXT WORLD TEST 1")
            self._line(log, f"START | {datetime.now().astimezone().isoformat()}")
            self._line(
                log,
                "CONFIG | learning=locked | assistance=none | seeds=test-only"
                " | combinations=unseen | names=unseen | paraphrases=unseen",
            )
            for index, seed in enumerate(seeds, 1):
                environment = TextRelationEnvironment(
                    seed, concept_split="test", assistance="none"
                )
                report = agent.run_episode(
                    environment, max_steps=2, explore=False, learn=False
                )
                result = _episode_result("test", environment, report)
                results.append(result)
                self._line(
                    log,
                    f"TEST-EPISODE | progress={index}/{len(seeds)}"
                    f" | seed={seed} | language={environment.task.language}"
                    f" | success={int(result.success)}"
                    f" | expected={result.expected_action}"
                    f" | actual={result.actual_action}"
                    f" | confidence={result.confidence:.6f}"
                    f" | instruction={result.instruction}",
                )
            unchanged = before == _file_hash(self.state_path)
            successes = sum(item.success for item in results)
            de_results = [
                item
                for item in results
                if _make_task(item.seed, "test").language == "de"
            ]
            en_results = [item for item in results if item not in de_results]
            self._line(
                log,
                f"TEST-SUMMARY | success={successes}/{len(results)}"
                f" | de={sum(item.success for item in de_results)}/{len(de_results)}"
                f" | en={sum(item.success for item in en_results)}/{len(en_results)}"
                f" | model_unchanged={int(unchanged)}",
            )
            self._line(log, f"END | {datetime.now().astimezone().isoformat()}")
        return TextTestResult(tuple(results), unchanged)

    def _line(self, log, line: str) -> None:
        log.write(line + "\n")
        self.emit(line)


def _make_task(seed: int, split: Literal["train", "test"]) -> TextTask:
    pairs = TRAIN_CONCEPT_PAIRS if split == "train" else TEST_CONCEPT_PAIRS
    mixed = _mix(seed)
    source_concept, target_concept = pairs[mixed % len(pairs)]
    source_slot, target_slot = ACTION_PAIRS[(mixed // len(pairs)) % len(ACTION_PAIRS)]
    language = "de" if (mixed // 17) % 2 == 0 else "en"

    source_traits = _assign_traits(
        SOURCE_CONCEPTS, source_concept, source_slot, mixed // 31
    )
    target_traits = _assign_traits(
        TARGET_CONCEPTS, target_concept, target_slot, mixed // 47
    )
    names = tuple(_pseudo_word(seed, slot) for slot in range(1, 4))
    source_word = _SURFACE[language][source_concept]
    target_word = _SURFACE[language][target_concept]
    if language == "de":
        instruction = (
            f"Lege das {source_word} Objekt neben das {target_word}."
            if split == "train"
            else f"Ordne das {source_word} Objekt neben dem {target_word} an."
        )
    else:
        instruction = (
            f"Place the {source_word} object next to the {target_word}."
            if split == "train"
            else f"Arrange the {source_word} object beside the {target_word}."
        )
    return TextTask(
        seed=seed,
        language=language,
        instruction=instruction,
        source_concept=source_concept,
        target_concept=target_concept,
        source_slot=source_slot,
        target_slot=target_slot,
        correct_actions=(
            f"select-source-{source_slot}",
            f"select-target-{target_slot}",
        ),
        names=names,  # type: ignore[arg-type]
        source_traits=source_traits,
        target_traits=target_traits,
    )


def _assign_traits(
    concepts: tuple[str, ...], wanted: str, wanted_slot: int, rotation: int
) -> tuple[str, str, str]:
    alternatives = [concept for concept in concepts if concept != wanted]
    offset = rotation % len(alternatives)
    alternatives = alternatives[offset:] + alternatives[:offset]
    result: list[str] = []
    alternative_index = 0
    for slot in range(1, 4):
        if slot == wanted_slot:
            result.append(wanted)
        else:
            result.append(alternatives[alternative_index])
            alternative_index += 1
    return tuple(result)  # type: ignore[return-value]


def _pseudo_word(seed: int, slot: int) -> str:
    value = abs(seed) * 5 + slot
    letters: list[str] = []
    while value:
        value, remainder = divmod(value, 26)
        letters.append(chr(ord("a") + remainder))
    return "navi" + "".join(reversed(letters or ["a"]))


def _selection_slot(action: str) -> int:
    parts = action.split("-")
    if len(parts) != 3 or parts[0] != "select" or parts[1] not in {"source", "target"}:
        raise ValueError(f"Ungültige Auswahlhandlung: {action}")
    return int(parts[2])


def _mix(value: int) -> int:
    mixed = value & 0xFFFFFFFFFFFFFFFF
    mixed ^= mixed >> 30
    mixed *= 0xBF58476D1CE4E5B9
    mixed &= 0xFFFFFFFFFFFFFFFF
    mixed ^= mixed >> 27
    mixed *= 0x94D049BB133111EB
    mixed &= 0xFFFFFFFFFFFFFFFF
    return mixed ^ (mixed >> 31)


def _agent(
    brain: NVBBrain, config: TextTrainConfig | TextTestConfig
) -> ExperienceAgent:
    return ExperienceAgent(
        brain,
        ExperienceConfig(
            curiosity=0.36,
            recall_limit=config.recall_limit,
            temporal_horizon=8,
            max_path_neurons=config.max_paths,
            neural_tick_interval=16 if config.speed_mode else 1,
            max_route_neurons=12000,
        ),
    )


def _episode_result(phase: str, environment: TextRelationEnvironment, report) -> TextEpisodeResult:
    thought = report.thoughts[-1]
    action = ">".join(report.actions)
    return TextEpisodeResult(
        phase=phase,
        seed=environment.seed,
        instruction=environment.task.instruction,
        expected_action=">".join(environment.task.correct_actions),
        actual_action=action,
        success=report.completed and report.total_reward > 0.0,
        confidence=thought.confidence,
        thought=thought,
    )


def _phase_marker(phase: str) -> str:
    return f"study:{TEXT_SUITE_ID}:phase:{phase}"


def _has_text_training(brain: NVBBrain) -> bool:
    return any(neuron_id.startswith(f"study:{TEXT_SUITE_ID}:") for neuron_id in brain.neurons)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_train(config: TextTrainConfig) -> None:
    if min(
        config.lesson_seeds,
        config.lesson_repetitions,
        config.reduced_episodes,
        config.autonomous_episodes,
        config.recall_limit,
        config.max_paths,
        config.mastery_window,
    ) <= 0:
        raise ValueError("Alle Textwelt-Trainingsgrenzen müssen positiv sein")
    if not 0.0 < config.mastery_ratio <= 1.0:
        raise ValueError("mastery_ratio muss zwischen 0 und 1 liegen")


def _validate_test(config: TextTestConfig) -> None:
    if min(config.episodes, config.recall_limit, config.max_paths) <= 0:
        raise ValueError("Alle Textwelt-Testgrenzen müssen positiv sein")
