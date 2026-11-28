"""Reproduzierbare variable MiniGrid-Pruefung mit menschenlesbarem NVB-Log."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from .brain import BrainConfig, NVBBrain
from .experience import (
    DeliberationTrace,
    ExperienceAgent,
    ExperienceConfig,
    ReflectionTrace,
    encode_observation,
)
from .minigrid_adapter import MiniGridAdapter, make_minigrid_environment


@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    suite_id: str
    title: str
    curriculum: tuple[tuple[str, ...], ...]
    skills: tuple[str, ...]
    actions: tuple[str, ...]
    curiosity: float
    novelty: float
    horizon: int

    @property
    def environments(self) -> tuple[str, ...]:
        return tuple(environment for level in self.curriculum for environment in level)


SUITES: dict[str, BenchmarkSuite] = {
    "variable-navigation": BenchmarkSuite(
        "variable-navigation",
        "Variable Navigation (5x5 bis 16x16)",
        (
            ("MiniGrid-Empty-Random-5x5-v0",),
            ("MiniGrid-Empty-Random-6x6-v0",),
            ("NVB-MiniGrid-Wall-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Wall-Turn-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Turn-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Avoid-5x5-v0",),
            ("MiniGrid-Dynamic-Obstacles-Random-5x5-v0",),
            ("MiniGrid-Empty-8x8-v0",),
            ("MiniGrid-Dynamic-Obstacles-Random-6x6-v0",),
            ("MiniGrid-FourRooms-v0",),
            ("MiniGrid-Dynamic-Obstacles-8x8-v0",),
            ("MiniGrid-Empty-16x16-v0",),
            ("MiniGrid-Dynamic-Obstacles-16x16-v0",),
        ),
        (
            "navigation-5x5",
            "navigation-6x6",
            "experience-wall-as-blocked",
            "turn-away-from-wall",
            "experience-object-as-blocked",
            "turn-away-from-obstacle",
            "navigate-around-static-obstacle",
            "small-moving-obstacles",
            "navigation-8x8",
            "moving-obstacles-6x6",
            "four-rooms-navigation",
            "moving-obstacles-8x8",
            "navigation-16x16",
            "large-dynamic-navigation",
        ),
        ("left", "right", "forward"),
        0.36,
        0.06,
        48,
    ),
    "variable-doors": BenchmarkSuite(
        "variable-doors",
        "Variable Schlüssel und Türen",
        (
            ("NVB-MiniGrid-Pickup-Empty-Guided-v0",),
            ("NVB-MiniGrid-Toggle-Empty-Guided-v0",),
            ("NVB-MiniGrid-Drop-Empty-Guided-v0",),
            ("NVB-MiniGrid-Pickup-Ahead-Guided-5x5-v0",),
            ("NVB-MiniGrid-Pickup-Ahead-5x5-v0",),
            ("NVB-MiniGrid-Pickup-One-5x5-v0",),
            ("MiniGrid-Fetch-5x5-N2-v0",),
            ("NVB-MiniGrid-Door-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Unlock-Ahead-Guided-v0",),
            ("NVB-MiniGrid-Unlock-Ahead-v0",),
            ("NVB-MiniGrid-Key-Pickup-Ahead-Guided-v0",),
            ("NVB-MiniGrid-Key-Pickup-Ahead-v0",),
            ("NVB-MiniGrid-Carry-Key-Then-Unlock-Guided-v0",),
            ("NVB-MiniGrid-Carry-Key-Then-Unlock-v0",),
            ("NVB-MiniGrid-Key-Ahead-Then-Unlock-Guided-v0",),
            ("NVB-MiniGrid-Key-Ahead-Then-Unlock-v0",),
            ("MiniGrid-Unlock-v0",),
            ("MiniGrid-DoorKey-5x5-v0",),
            ("MiniGrid-DoorKey-6x6-v0",),
            ("MiniGrid-UnlockPickup-v0",),
            (
                "MiniGrid-DoorKey-8x8-v0",
                "MiniGrid-KeyCorridorS3R1-v0",
            ),
            (
                "MiniGrid-MultiRoom-N2-S4-v0",
                "MiniGrid-KeyCorridorS4R3-v0",
            ),
            (
                "MiniGrid-DoorKey-16x16-v0",
                "MiniGrid-MultiRoom-N4-S5-v1",
                "MiniGrid-KeyCorridorS5R3-v0",
            ),
            (
                "MiniGrid-MultiRoom-N6-v0",
                "MiniGrid-KeyCorridorS6R3-v0",
            ),
        ),
        (
            "experience-empty-pickup-as-ineffective",
            "experience-empty-toggle-as-ineffective",
            "experience-empty-drop-as-ineffective",
            "execute-pickup-with-object-ahead",
            "choose-pickup-with-object-ahead",
            "approach-and-pick-up-one-object",
            "select-and-pick-up-requested-object",
            "experience-locked-door-as-blocked",
            "execute-toggle-with-key-and-door-ahead",
            "choose-toggle-with-key-and-door-ahead",
            "execute-pickup-with-matching-key-ahead",
            "choose-pickup-with-matching-key-ahead",
            "compose-forward-and-toggle",
            "choose-forward-then-toggle-among-all-actions",
            "compose-pickup-forward-and-toggle",
            "choose-pickup-forward-toggle-among-all-actions",
            "find-key-and-unlock-door",
            "unlock-then-reach-goal-5x5",
            "unlock-then-reach-goal-6x6",
            "unlock-and-pick-up-behind-door",
            "small-key-corridors",
            "multi-room-key-transfer",
            "large-door-and-multi-room-transfer",
            "large-key-corridors",
        ),
        ("left", "right", "forward", "pickup", "drop", "toggle"),
        0.43,
        0.08,
        96,
    ),
    "extreme-mixed": BenchmarkSuite(
        "extreme-mixed",
        "Extrem gemischt und generiert",
        (
            ("MiniGrid-Empty-Random-5x5-v0",),
            ("MiniGrid-Empty-Random-6x6-v0",),
            ("NVB-MiniGrid-Wall-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Wall-Turn-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Turn-Guided-v0",),
            ("NVB-MiniGrid-Obstacle-Avoid-5x5-v0",),
            ("MiniGrid-Dynamic-Obstacles-Random-5x5-v0",),
            ("NVB-MiniGrid-Pickup-Empty-Guided-v0",),
            ("NVB-MiniGrid-Toggle-Empty-Guided-v0",),
            ("NVB-MiniGrid-Drop-Empty-Guided-v0",),
            ("NVB-MiniGrid-Pickup-Ahead-Guided-5x5-v0",),
            ("NVB-MiniGrid-Pickup-Ahead-5x5-v0",),
            ("NVB-MiniGrid-Pickup-One-5x5-v0",),
            ("MiniGrid-Fetch-5x5-N2-v0",),
            ("NVB-MiniGrid-Door-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Unlock-Ahead-Guided-v0",),
            ("NVB-MiniGrid-Unlock-Ahead-v0",),
            ("NVB-MiniGrid-Key-Pickup-Ahead-Guided-v0",),
            ("NVB-MiniGrid-Key-Pickup-Ahead-v0",),
            ("NVB-MiniGrid-Carry-Key-Then-Unlock-Guided-v0",),
            ("NVB-MiniGrid-Carry-Key-Then-Unlock-v0",),
            ("NVB-MiniGrid-Key-Ahead-Then-Unlock-Guided-v0",),
            ("NVB-MiniGrid-Key-Ahead-Then-Unlock-v0",),
            ("MiniGrid-Unlock-v0",),
            ("MiniGrid-DoorKey-5x5-v0",),
            (
                "MiniGrid-DoorKey-6x6-v0",
                "MiniGrid-UnlockPickup-v0",
            ),
            (
                "MiniGrid-DoorKey-8x8-v0",
                "MiniGrid-KeyCorridorS3R1-v0",
            ),
            ("NVB-MiniGrid-Lava-Blocked-Guided-v0",),
            ("NVB-MiniGrid-Lava-Turn-Guided-v0",),
            ("NVB-MiniGrid-Lava-Avoid-5x5-v0",),
            (
                "MiniGrid-DoorKey-16x16-v0",
                "MiniGrid-LavaCrossingS11N5-v0",
            ),
            (
                "MiniGrid-KeyCorridorS6R3-v0",
                "MiniGrid-MemoryS17Random-v0",
            ),
            (
                "MiniGrid-ObstructedMaze-2Dlhb-v1",
                "MiniGrid-WFC-MazeSimple-v0",
            ),
            (
                "MiniGrid-ObstructedMaze-Full-v1",
                "MiniGrid-WFC-DungeonMazeScaled-v0",
                "MiniGrid-WFC-RoomsFabric-v0",
            ),
        ),
        (
            "navigation-5x5",
            "navigation-6x6",
            "experience-wall-as-blocked",
            "turn-away-from-wall",
            "experience-object-as-blocked",
            "turn-away-from-obstacle",
            "navigate-around-static-obstacle",
            "small-moving-obstacles",
            "experience-empty-pickup-as-ineffective",
            "experience-empty-toggle-as-ineffective",
            "experience-empty-drop-as-ineffective",
            "execute-pickup-with-object-ahead",
            "choose-pickup-with-object-ahead",
            "approach-and-pick-up-one-object",
            "select-and-pick-up-requested-object",
            "experience-locked-door-as-blocked",
            "execute-toggle-with-key-and-door-ahead",
            "choose-toggle-with-key-and-door-ahead",
            "execute-pickup-with-matching-key-ahead",
            "choose-pickup-with-matching-key-ahead",
            "compose-forward-and-toggle",
            "choose-forward-then-toggle-among-all-actions",
            "compose-pickup-forward-and-toggle",
            "choose-pickup-forward-toggle-among-all-actions",
            "find-key-and-unlock-door",
            "unlock-then-reach-goal-5x5",
            "unlock-and-transfer-6x6",
            "small-key-corridors",
            "experience-lava-as-hazard",
            "turn-away-from-lava",
            "navigate-around-lava",
            "large-door-and-lava-navigation",
            "memory-and-large-key-corridors",
            "obstructed-and-generated-mazes",
            "full-obstruction-and-generated-worlds",
        ),
        ("left", "right", "forward", "pickup", "drop", "toggle"),
        0.48,
        0.10,
        160,
    ),
}

# Bedeutungsnamen der unmittelbar vorherigen Curriculum-Version. Alte
# numerische Marker werden einmalig darauf abgebildet, damit eingefuegte
# Lehrstufen ein bereits erreichtes Wissen nicht versehentlich verschieben.
LEGACY_CURRICULUM_SKILLS: dict[str, tuple[str, ...]] = {
    "variable-navigation": (
        "navigation-5x5",
        "navigation-6x6",
        "navigation-and-small-obstacles",
        "rooms-and-moving-obstacles",
        "large-navigation",
        "large-dynamic-navigation",
    ),
    "variable-doors": (
        "execute-pickup-with-object-ahead",
        "choose-pickup-with-object-ahead",
        "approach-and-pick-up-one-object",
        "select-and-pick-up-requested-object",
        "execute-toggle-with-key-and-door-ahead",
        "choose-toggle-with-key-and-door-ahead",
        "execute-pickup-with-matching-key-ahead",
        "choose-pickup-with-matching-key-ahead",
        "compose-forward-and-toggle",
        "choose-forward-then-toggle-among-all-actions",
        "compose-pickup-forward-and-toggle",
        "choose-pickup-forward-toggle-among-all-actions",
        "find-key-and-unlock-door",
        "unlock-then-reach-goal-5x5",
        "unlock-then-reach-goal-6x6",
        "unlock-and-pick-up-behind-door",
        "small-key-corridors",
        "multi-room-key-transfer",
        "large-door-and-multi-room-transfer",
        "large-key-corridors",
    ),
    "extreme-mixed": (
        "navigation-5x5",
        "navigation-6x6",
        "execute-pickup-with-object-ahead",
        "choose-pickup-with-object-ahead",
        "approach-and-pick-up-one-object",
        "select-and-pick-up-requested-object",
        "execute-toggle-with-key-and-door-ahead",
        "choose-toggle-with-key-and-door-ahead",
        "execute-pickup-with-matching-key-ahead",
        "choose-pickup-with-matching-key-ahead",
        "compose-forward-and-toggle",
        "choose-forward-then-toggle-among-all-actions",
        "compose-pickup-forward-and-toggle",
        "choose-pickup-forward-toggle-among-all-actions",
        "find-key-and-unlock-door",
        "unlock-then-reach-goal-5x5",
        "unlock-and-transfer-6x6",
        "small-key-corridors",
        "large-door-and-lava-navigation",
        "memory-and-large-key-corridors",
        "obstructed-and-generated-mazes",
        "full-obstruction-and-generated-worlds",
    ),
}

# Alte Modelle kennen die neu eingefuehrten Hindernis-Voraussetzungen noch
# nicht. Sie behalten saemtliche Neuronen und Erfahrungen, beginnen beim
# ersten Lauf dieser Version aber einmal an der passenden Grundlagenstufe.
LEGACY_FOUNDATION_REENTRY: dict[str, tuple[int, str]] = {
    "variable-navigation": (2, "experience-wall-as-blocked"),
    "variable-doors": (4, "experience-locked-door-as-blocked"),
    "extreme-mixed": (2, "experience-wall-as-blocked"),
}

CURRICULUM_REVISION = 2
REVISION_REENTRY: dict[str, str] = {
    "variable-doors": "experience-empty-pickup-as-ineffective",
    "extreme-mixed": "experience-empty-pickup-as-ineffective",
}


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    suite_id: str = "variable-navigation"
    training_episodes: int = 40
    evaluation_episodes: int = 6
    until_mastered: bool = False
    seed: int = 71
    render: bool = False
    render_delay: float = 0.0
    checkpoint_interval: int = 5
    recall_limit: int = 192
    max_paths: int = 60000
    speed_mode: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkEpisode:
    phase: str
    index: int
    environment_id: str
    seed: int
    width: int
    height: int
    curriculum_level: int
    curriculum_levels: int
    automatic_step_budget: int
    steps: int
    success: bool
    total_reward: float
    mean_error: float
    mean_uncertainty: float
    unknown_decisions: int
    exploratory_decisions: int
    stagnations: int
    new_consequences: int
    dominant_action: str
    dominant_share: float
    end_reason: str
    problems: tuple[str, ...]
    action_sequence: tuple[str, ...] = ()
    position_sequence: tuple[tuple[int, int], ...] = ()
    thought_sequence: tuple[DeliberationTrace, ...] = ()
    reflection_sequence: tuple[ReflectionTrace, ...] = ()


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    baseline: tuple[BenchmarkEpisode, ...]
    training: tuple[BenchmarkEpisode, ...]
    evaluation: tuple[BenchmarkEpisode, ...]
    state_path: Path
    log_path: Path
    retention: tuple[BenchmarkEpisode, ...] = ()


class MiniGridBenchmark:
    def __init__(
        self,
        state_path: str | Path,
        log_path: str | Path,
        config: BenchmarkConfig,
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        if config.suite_id not in SUITES:
            raise ValueError(f"Unbekannte Testsuite: {config.suite_id}")
        if config.training_episodes <= 0 or config.evaluation_episodes <= 0:
            raise ValueError("Folgenzahlen muessen positiv sein")
        if config.checkpoint_interval <= 0:
            raise ValueError("Speichergrenze muss positiv sein")
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.config = config
        self.suite = SUITES[config.suite_id]
        if len(self.suite.skills) != len(self.suite.curriculum):
            raise ValueError("Jede Curriculum-Stufe benoetigt genau einen Faehigkeitsnamen")
        self.emit = emit or (lambda line: print(line, flush=True))
        if self.state_path.exists():
            self.brain = NVBBrain.load(self.state_path)
            self.origin = "fortgesetzt"
        else:
            self.brain = NVBBrain(
                BrainConfig(
                    seed=config.seed,
                    structural_interval=0,
                    max_neurons=180000,
                    max_connections_per_neuron=384,
                    enable_neurogenesis=False,
                )
            )
            self.origin = "neu"
        self.curriculum_level = self._read_curriculum_level()
        self.agent = ExperienceAgent(
            self.brain,
            ExperienceConfig(
                curiosity=self.suite.curiosity,
                novelty_drive=self.suite.novelty,
                recall_limit=(
                    min(config.recall_limit, 64)
                    if config.speed_mode
                    else config.recall_limit
                ),
                temporal_horizon=self.suite.horizon,
                max_path_neurons=config.max_paths,
                # Jede Handlung wird weiterhin lokal gelernt. Nur die teure
                # globale Impulswelle wird im Schnellmodus gebuendelt.
                neural_tick_interval=32 if config.speed_mode else 1,
            ),
        )

    def run(self) -> BenchmarkResult:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        baseline: tuple[BenchmarkEpisode, ...] = ()
        training: tuple[BenchmarkEpisode, ...] = ()
        evaluation: tuple[BenchmarkEpisode, ...] = ()
        retention: tuple[BenchmarkEpisode, ...] = ()
        with self.log_path.open("a", encoding="utf-8", buffering=1) as log:
            self._line(log, "=" * 78)
            self._line(log, "NVB VARIABLE MINIGRID BENCHMARK 1")
            self._line(log, f"START | {datetime.now().astimezone().isoformat()}")
            self._line(
                log,
                "CONFIG"
                f" | suite={self.suite.suite_id}"
                f" | title={self.suite.title}"
                f" | model={self.state_path.resolve()}"
                f" | origin={self.origin}"
                f" | training={'until-mastered' if self.config.until_mastered else self.config.training_episodes}"
                f" | evaluation={self.config.evaluation_episodes}"
                " | step_budget=automatic-environment-limit"
                " | learning=online-per-action"
                f" | speed_mode={int(self.config.speed_mode)}"
                f" | neural_tick_interval={self.agent.config.neural_tick_interval}"
                f" | curriculum={self.curriculum_level + 1}/{len(self.suite.curriculum)}"
                f" | base_seed={self.config.seed}",
            )
            try:
                self._store_curriculum_level(self.curriculum_level)
                baseline_specs = tuple(self._evaluation_specs(self.curriculum_level))
                baseline = self._phase(log, "baseline", baseline_specs, learn=False)
                training = self._training_phase(log)
                self.brain.save(self.state_path)
                evaluation = self._phase(log, "evaluation", baseline_specs, learn=False)
                retention_specs = tuple(
                    self._retention_specs(self.curriculum_level)
                )
                retention = self._phase(
                    log, "retention", retention_specs, learn=False
                )
                self.brain.save(self.state_path)
                self._summary(log, baseline, training, evaluation, retention)
            except KeyboardInterrupt:
                # Der UI-Stopknopf sendet SIGINT. Bereits einzeln gelernte
                # Handlungsfolgen und die Curriculum-Stufe bleiben erhalten.
                self.brain.save(self.state_path)
                self._line(
                    log,
                    f"STOPPED | reason=user | curriculum={self.curriculum_level + 1}/{len(self.suite.curriculum)}"
                    f" | tick={self.brain.tick} | model_saved=1",
                )
            self._line(log, f"END | {datetime.now().astimezone().isoformat()}")
        return BenchmarkResult(
            baseline,
            training,
            evaluation,
            self.state_path,
            self.log_path,
            retention,
        )

    def _evaluation_specs(self, level: int) -> Iterable[tuple[int, str, int, int]]:
        offset = 900_000
        environments = self.suite.curriculum[level]
        for index in range(self.config.evaluation_episodes):
            environment = environments[index % len(environments)]
            yield index + 1, environment, self.config.seed + offset + index * 8191, level

    def _retention_specs(self, highest_level: int) -> Iterable[tuple[int, str, int, int]]:
        """Prueft alte und neue Faehigkeiten gleichmaessig ohne Nachlernen."""

        count = self.config.evaluation_episodes
        if count == 1 or highest_level <= 0:
            levels = (highest_level,)
        else:
            levels = tuple(
                round(index * highest_level / (count - 1))
                for index in range(count)
            )
        offset = 1_800_000
        for index, level in enumerate(levels):
            environments = self.suite.curriculum[level]
            environment = environments[index % len(environments)]
            yield index + 1, environment, self.config.seed + offset + index * 12289, level

    def _actions_for(self, environment_id: str) -> tuple[str, ...]:
        ineffective_actions = {
            "NVB-MiniGrid-Pickup-Empty-Guided-v0": "pickup",
            "NVB-MiniGrid-Toggle-Empty-Guided-v0": "toggle",
            "NVB-MiniGrid-Drop-Empty-Guided-v0": "drop",
        }
        if environment_id in ineffective_actions:
            return (ineffective_actions[environment_id],)
        if environment_id in {
            "NVB-MiniGrid-Wall-Blocked-Guided-v0",
            "NVB-MiniGrid-Obstacle-Blocked-Guided-v0",
            "NVB-MiniGrid-Door-Blocked-Guided-v0",
            "NVB-MiniGrid-Lava-Blocked-Guided-v0",
        }:
            return ("forward",)
        if environment_id in {
            "NVB-MiniGrid-Obstacle-Turn-Guided-v0",
            "NVB-MiniGrid-Wall-Turn-Guided-v0",
            "NVB-MiniGrid-Lava-Turn-Guided-v0",
        }:
            return ("left", "right")
        if environment_id in {
            "NVB-MiniGrid-Obstacle-Avoid-5x5-v0",
            "NVB-MiniGrid-Lava-Avoid-5x5-v0",
        }:
            return ("left", "right", "forward")
        if environment_id == "NVB-MiniGrid-Pickup-Ahead-Guided-5x5-v0":
            return ("pickup",)
        if environment_id == "NVB-MiniGrid-Key-Pickup-Ahead-Guided-v0":
            return ("pickup",)
        if environment_id == "NVB-MiniGrid-Carry-Key-Then-Unlock-Guided-v0":
            return ("forward", "toggle")
        if environment_id == "NVB-MiniGrid-Key-Ahead-Then-Unlock-Guided-v0":
            return ("forward", "pickup", "toggle")
        if environment_id == "NVB-MiniGrid-Unlock-Ahead-Guided-v0":
            return ("toggle",)
        return self.suite.actions

    def _phase(
        self,
        log,
        phase: str,
        specs: tuple[tuple[int, str, int, int], ...],
        *,
        learn: bool,
    ) -> tuple[BenchmarkEpisode, ...]:
        reports: list[BenchmarkEpisode] = []
        self._line(log, f"PHASE | {phase} | episodes={len(specs)} | learn={int(learn)}")
        for index, environment_id, seed, level in specs:
            adapter = make_minigrid_environment(
                environment_id,
                seed=seed,
                render=self.config.render,
                render_delay=self.config.render_delay if self.config.render else 0.0,
                actions=self._actions_for(environment_id),
            )
            try:
                report = self._run_episode(
                    adapter, phase, index, environment_id, seed, level, learn=learn
                )
            finally:
                adapter.close()
            reports.append(report)
            self._episode_line(log, report, len(specs))
            self._thought_lines(log, report)
            if learn and index % self.config.checkpoint_interval == 0:
                self.brain.save(self.state_path)
                self._line(log, f"CHECKPOINT | episode={index} | tick={self.brain.tick}")
        return tuple(reports)

    def _training_phase(self, log) -> tuple[BenchmarkEpisode, ...]:
        reports: list[BenchmarkEpisode] = []
        recent: deque[bool] = deque(maxlen=5)
        start = self.brain.tick + 1
        total: int | str = (
            "until-mastered"
            if self.config.until_mastered
            else self.config.training_episodes
        )
        self._line(log, f"PHASE | training | episodes={total} | learn=1")
        self._line(
            log,
            f"CURRICULUM | level={self.curriculum_level + 1}/{len(self.suite.curriculum)}"
            f" | focus={self.suite.skills[self.curriculum_level]}"
            " | policy=promote-after-3-of-4 | mastery-after-4-of-5"
            " | fallback-after-0-of-5",
        )
        if self.config.until_mastered and self._is_mastered():
            self._line(log, "CURRICULUM | action=already-mastered | training-skipped=1")
            return ()
        offset = 0
        while self.config.until_mastered or offset < self.config.training_episodes:
            index = offset + 1
            level = self.curriculum_level
            environments = self.suite.curriculum[level]
            environment_id = environments[(start + offset * 17) % len(environments)]
            seed = self.config.seed + start + index * 104729
            adapter = make_minigrid_environment(
                environment_id,
                seed=seed,
                render=self.config.render,
                render_delay=self.config.render_delay if self.config.render else 0.0,
                actions=self._actions_for(environment_id),
            )
            try:
                report = self._run_episode(
                    adapter,
                    "training",
                    index,
                    environment_id,
                    seed,
                    level,
                    learn=True,
                )
            finally:
                adapter.close()
            reports.append(report)
            recent.append(report.success)
            self._episode_line(log, report, total)
            self._thought_lines(log, report)

            old_level = self.curriculum_level
            if (
                len(recent) >= 4
                and sum(tuple(recent)[-4:]) >= 3
                and old_level < len(self.suite.curriculum) - 1
            ):
                self.curriculum_level += 1
                recent.clear()
                self._curriculum_change(log, index, old_level, "promote", "3-of-4-success")
            elif len(recent) == 5 and not any(recent) and old_level > 0:
                self.curriculum_level -= 1
                recent.clear()
                self._curriculum_change(log, index, old_level, "fallback", "0-of-5-success")

            if (
                self.config.until_mastered
                and self.curriculum_level == len(self.suite.curriculum) - 1
                and len(recent) == 5
                and sum(recent) >= 4
            ):
                self._store_mastery()
                self.brain.save(self.state_path)
                self._line(
                    log,
                    f"CURRICULUM | episode={index} | action=mastered"
                    f" | level={self.curriculum_level + 1}/{len(self.suite.curriculum)}"
                    " | reason=4-of-5-success | model_saved=1",
                )
                break

            if index % self.config.checkpoint_interval == 0:
                self.brain.save(self.state_path)
                self._line(log, f"CHECKPOINT | episode={index} | tick={self.brain.tick}")
            offset += 1
        return tuple(reports)

    def _curriculum_change(
        self, log, episode: int, old_level: int, action: str, reason: str
    ) -> None:
        self._store_curriculum_level(self.curriculum_level)
        self.brain.save(self.state_path)
        self._line(
            log,
            f"CURRICULUM | episode={episode} | action={action}"
            f" | from={old_level + 1} | to={self.curriculum_level + 1}"
            f" | total={len(self.suite.curriculum)} | reason={reason}"
            f" | focus={self.suite.skills[self.curriculum_level]}",
        )

    def _curriculum_prefix(self) -> str:
        return f"curriculum:{self.suite.suite_id}:level:"

    def _curriculum_skill_prefix(self) -> str:
        return f"curriculum:{self.suite.suite_id}:skill:"

    def _curriculum_revision_id(self) -> str:
        return f"curriculum:{self.suite.suite_id}:revision:{CURRICULUM_REVISION}"

    def _read_curriculum_level(self) -> int:
        skill_prefix = self._curriculum_skill_prefix()
        for neuron_id in self.brain.neurons:
            if not neuron_id.startswith(skill_prefix):
                continue
            encoded = neuron_id[len(skill_prefix) :]
            try:
                skill = bytes.fromhex(encoded).decode("utf-8")
                reentry_skill = REVISION_REENTRY.get(self.suite.suite_id)
                if (
                    reentry_skill is not None
                    and self._curriculum_revision_id() not in self.brain.neurons
                ):
                    return self.suite.skills.index(reentry_skill)
                return self.suite.skills.index(skill)
            except (ValueError, UnicodeDecodeError):
                continue
        prefix = self._curriculum_prefix()
        levels: list[int] = []
        for neuron_id in self.brain.neurons:
            if neuron_id.startswith(prefix):
                try:
                    levels.append(int(neuron_id[len(prefix) :]))
                except ValueError:
                    continue
        legacy_level = max(levels, default=0)
        reentry = LEGACY_FOUNDATION_REENTRY.get(self.suite.suite_id)
        if reentry is not None and legacy_level >= reentry[0]:
            return self.suite.skills.index(reentry[1])
        legacy_skills = LEGACY_CURRICULUM_SKILLS.get(self.suite.suite_id, ())
        if 0 <= legacy_level < len(legacy_skills):
            legacy_skill = legacy_skills[legacy_level]
            if legacy_skill in self.suite.skills:
                return self.suite.skills.index(legacy_skill)
        return min(legacy_level, len(self.suite.curriculum) - 1)

    def _store_curriculum_level(self, level: int) -> None:
        prefix = self._curriculum_prefix()
        skill_prefix = self._curriculum_skill_prefix()
        skill = self.suite.skills[level]
        skill_id = skill_prefix + skill.encode("utf-8").hex()
        for neuron_id in tuple(self.brain.neurons):
            if (
                neuron_id.startswith(prefix) and neuron_id != f"{prefix}{level}"
            ) or (
                neuron_id.startswith(skill_prefix) and neuron_id != skill_id
            ):
                self.brain.remove_neuron(neuron_id)
        neuron_id = f"{prefix}{level}"
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id,
                labels={"curriculum", f"suite:{self.suite.suite_id}", f"level:{level}"},
            )
        if skill_id not in self.brain.neurons:
            self.brain.add_neuron(
                skill_id,
                labels={"curriculum", f"suite:{self.suite.suite_id}", f"skill:{skill}"},
            )
        revision_id = self._curriculum_revision_id()
        if revision_id not in self.brain.neurons:
            self.brain.add_neuron(
                revision_id,
                labels={
                    "curriculum",
                    f"suite:{self.suite.suite_id}",
                    f"revision:{CURRICULUM_REVISION}",
                },
            )

    def _mastery_id(self) -> str:
        return f"curriculum:{self.suite.suite_id}:mastered"

    def _is_mastered(self) -> bool:
        return self._mastery_id() in self.brain.neurons

    def _store_mastery(self) -> None:
        neuron_id = self._mastery_id()
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id,
                labels={"curriculum", "mastered", f"suite:{self.suite.suite_id}"},
            )

    def _run_episode(
        self,
        environment: MiniGridAdapter,
        phase: str,
        index: int,
        environment_id: str,
        seed: int,
        curriculum_level: int,
        *,
        learn: bool,
    ) -> BenchmarkEpisode:
        self.agent.reset_short_term_memory()
        observation = environment.reset()
        base = getattr(environment.environment, "unwrapped", environment.environment)
        width = int(getattr(base, "width", 0))
        height = int(getattr(base, "height", 0))
        automatic_step_budget = int(getattr(base, "max_steps", 0) or 0)
        total_reward = 0.0
        errors: list[float] = []
        uncertainties: list[float] = []
        actions: Counter[str] = Counter()
        action_sequence: list[str] = []
        thought_sequence: list[DeliberationTrace] = []
        reflection_sequence: list[ReflectionTrace] = []
        raw_position = getattr(base, "agent_pos", None)
        position_sequence: list[tuple[int, int]] = []
        if raw_position is not None:
            position_sequence.append((int(raw_position[0]), int(raw_position[1])))
        unknown = exploratory = stagnations = new_consequences = 0
        success = False
        end_reason = "environment-running"
        steps = 0
        while True:
            steps += 1
            decision = self.agent.decide(
                observation,
                environment.available_actions(),
                explore=learn,
                record=learn,
            )
            outcome = environment.act(decision.action)
            thought_sequence.append(decision.deliberation)
            actions[decision.action] += 1
            action_sequence.append(decision.action)
            raw_position = getattr(base, "agent_pos", None)
            if raw_position is not None:
                position_sequence.append((int(raw_position[0]), int(raw_position[1])))
            uncertainties.append(decision.prediction.uncertainty)
            unknown += int(decision.prediction.evidence <= 1e-12)
            exploratory += int(decision.exploratory)
            next_context = encode_observation(
                outcome.observation, limit=self.agent.config.max_percepts
            )
            stagnations += int(
                next_context == decision.context and abs(outcome.reward) < 1e-12
            )
            if learn:
                learned = self.agent.learn(decision, outcome)
                reflection_sequence.append(learned.reflection)
                errors.append(abs(learned.prediction_error))
                new_consequences += learned.new_consequences
            else:
                reflection_sequence.append(self.agent.reflect(decision, outcome))
            total_reward += float(outcome.reward)
            observation = outcome.observation
            if outcome.done:
                end_reason = outcome.info or "environment-done"
                success = (
                    total_reward > 0.0 or "lesson-completed" in end_reason
                )
                break
        dominant_action, dominant_count = actions.most_common(1)[0] if actions else ("-", 0)
        dominant_share = dominant_count / steps if steps else 0.0
        mean_error = sum(errors) / len(errors) if errors else 0.0
        mean_uncertainty = (
            sum(uncertainties) / len(uncertainties) if uncertainties else 0.0
        )
        problems = _diagnose(
            success=success,
            steps=steps,
            stagnations=stagnations,
            unknown=unknown,
            mean_uncertainty=mean_uncertainty,
            dominant_share=dominant_share,
            total_reward=total_reward,
            end_reason=end_reason,
        )
        return BenchmarkEpisode(
            phase,
            index,
            environment_id,
            seed,
            width,
            height,
            curriculum_level,
            len(self.suite.curriculum),
            automatic_step_budget,
            steps,
            success,
            total_reward,
            mean_error,
            mean_uncertainty,
            unknown,
            exploratory,
            stagnations,
            new_consequences,
            dominant_action,
            dominant_share,
            end_reason,
            problems,
            tuple(action_sequence),
            tuple(position_sequence),
            tuple(thought_sequence),
            tuple(reflection_sequence),
        )

    def _episode_line(self, log, report: BenchmarkEpisode, total: int | str) -> None:
        problems = ",".join(report.problems) if report.problems else "none"
        self._line(
            log,
            "EPISODE"
            f" | phase={report.phase}"
            f" | progress={report.index}/{total}"
            f" | env={report.environment_id}"
            f" | seed={report.seed}"
            f" | size={report.width}x{report.height}"
            f" | curriculum={report.curriculum_level + 1}/{report.curriculum_levels}"
            f" | auto_budget={report.automatic_step_budget or 'environment'}"
            f" | success={int(report.success)}"
            f" | reward={report.total_reward:.6f}"
            f" | steps={report.steps}"
            f" | mean_error={report.mean_error:.6f}"
            f" | uncertainty={report.mean_uncertainty:.6f}"
            f" | unknown={report.unknown_decisions}"
            f" | exploratory={report.exploratory_decisions}"
            f" | stagnation={report.stagnations}"
            f" | new_links={report.new_consequences}"
            f" | dominant={report.dominant_action}:{report.dominant_share:.3f}"
            f" | end={report.end_reason}"
            f" | problems={problems}",
        )

    def _thought_lines(self, log, report: BenchmarkEpisode) -> None:
        """Schreibt die vollstaendige Abwaegung getrennt vom kompakten Ergebnis."""

        for step, thought in enumerate(report.thought_sequence, 1):
            log.write(
                "THOUGHT"
                f" | phase={report.phase} | episode={report.index} | step={step}"
                f" | {thought.compact()}\n"
            )
            if step <= len(report.reflection_sequence):
                reflection = report.reflection_sequence[step - 1]
                log.write(
                    "REFLECTION"
                    f" | phase={report.phase} | episode={report.index} | step={step}"
                    f" | {reflection.compact()}\n"
                )

    def _summary(
        self,
        log,
        baseline: tuple[BenchmarkEpisode, ...],
        training: tuple[BenchmarkEpisode, ...],
        evaluation: tuple[BenchmarkEpisode, ...],
        retention: tuple[BenchmarkEpisode, ...],
    ) -> None:
        before = _aggregate(baseline)
        during = _aggregate(training)
        after = _aggregate(evaluation)
        self._line(
            log,
            "SUMMARY"
            f" | baseline_success={before[0]}/{len(baseline)}"
            f" | training_success={during[0]}/{len(training)}"
            f" | evaluation_success={after[0]}/{len(evaluation)}"
            f" | baseline_reward={before[1]:.6f}"
            f" | evaluation_reward={after[1]:.6f}"
            f" | reward_delta={after[1] - before[1]:.6f}"
            f" | baseline_steps={before[2]:.2f}"
            f" | evaluation_steps={after[2]:.2f}"
            f" | neurons={len(self.brain.neurons)}"
            f" | connections={len(self.brain.connections)}"
            f" | tick={self.brain.tick}",
        )
        problem_counts = Counter(
            problem for report in evaluation for problem in report.problems
        )
        self._line(
            log,
            "PROBLEM-SUMMARY | "
            + (
                " | ".join(
                    f"{name}={count}" for name, count in problem_counts.most_common()
                )
                if problem_counts
                else "none"
            ),
        )
        retained = _aggregate(retention)
        self._line(
            log,
            "RETENTION-SUMMARY"
            f" | success={retained[0]}/{len(retention)}"
            f" | mean_reward={retained[1]:.6f}"
            f" | mean_steps={retained[2]:.2f}"
            f" | highest_level={self.curriculum_level + 1}/{len(self.suite.curriculum)}",
        )

    def _line(self, log, line: str) -> None:
        log.write(line + "\n")
        self.emit(line)


def suite_choices() -> tuple[tuple[str, str], ...]:
    return tuple((suite_id, suite.title) for suite_id, suite in SUITES.items())


def _aggregate(reports: tuple[BenchmarkEpisode, ...]) -> tuple[int, float, float]:
    if not reports:
        return 0, 0.0, 0.0
    success = sum(report.success for report in reports)
    reward = sum(report.total_reward for report in reports) / len(reports)
    steps = sum(report.steps for report in reports) / len(reports)
    return success, reward, steps


def _diagnose(
    *,
    success: bool,
    steps: int,
    stagnations: int,
    unknown: int,
    mean_uncertainty: float,
    dominant_share: float,
    total_reward: float,
    end_reason: str,
) -> tuple[str, ...]:
    if success:
        return ()
    problems: list[str] = []
    if abs(total_reward) <= 1e-12:
        problems.append("NO_GOAL_SIGNAL")
    if steps and stagnations / steps >= 0.25:
        problems.append("STAGNATION")
    if dominant_share >= 0.65:
        problems.append("ACTION_COLLAPSE")
    if steps and unknown / steps >= 0.45:
        problems.append("TOO_MANY_UNKNOWN_STATES")
    if mean_uncertainty >= 0.70:
        problems.append("HIGH_UNCERTAINTY")
    if end_reason == "runner-limit" or "truncated" in end_reason:
        problems.append("TIME_LIMIT")
    return tuple(problems or ("UNRESOLVED_STRATEGY",))
