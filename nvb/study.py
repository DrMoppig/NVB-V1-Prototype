"""Strikt getrenntes MiniGrid-Lehr- und Pruefprotokoll fuer NVB.

Training und Test teilen nur die gespeicherte NVB-Datei. Trainings-Seeds,
Test-Seeds, Hilfen und der optimale Referenzweg bleiben technisch getrennt.
Der Oracle-Pfad wird ausschliesslich vom Evaluator gelesen und niemals als
Wahrnehmung oder Belohnung an das NVB uebergeben.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from .benchmark import BenchmarkConfig, BenchmarkEpisode, MiniGridBenchmark
from .minigrid_adapter import make_minigrid_environment


LEDGER_HEADER = "NVB-SEED-LEDGER 1"
_SEED_NAMESPACE = {
    "lesson": 1_000_000,
    "reduced": 20_000_000,
    "autonomous": 40_000_000,
    "refinement": 60_000_000,
    "remediation": 70_000_000,
    "test": 80_000_000,
}


@dataclass(frozen=True, slots=True)
class SeedRecord:
    suite_id: str
    phase: str
    level: int
    seed: int
    environment_id: str


class SeedLedger:
    """Kleines eigenes Format, das Seed-Leckage zwischen Phasen verhindert."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records = self._load()

    def _load(self) -> list[SeedRecord]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].strip() != LEDGER_HEADER:
            raise ValueError(f"Ungueltiges NVB-Seed-Ledger: {self.path}")
        records: list[SeedRecord] = []
        for number, line in enumerate(lines[1:], 2):
            if not line.strip():
                continue
            parts = line.split("|")
            if len(parts) != 5:
                raise ValueError(f"Ungueltiger Seed-Eintrag in Zeile {number}")
            suite_id, phase, level, seed, environment_id = parts
            records.append(
                SeedRecord(suite_id, phase, int(level), int(seed), environment_id)
            )
        return records

    @property
    def used_seeds(self) -> set[int]:
        return {record.seed for record in self.records}

    def allocate(
        self,
        *,
        suite_id: str,
        phase: str,
        level: int,
        environment_id: str,
        count: int,
        base_seed: int,
    ) -> tuple[int, ...]:
        if phase not in _SEED_NAMESPACE:
            raise ValueError(f"Unbekannte Seed-Phase: {phase}")
        if count < 0:
            raise ValueError("Seed-Anzahl darf nicht negativ sein")
        used = self.used_seeds
        serial = sum(
            record.suite_id == suite_id and record.phase == phase
            for record in self.records
        )
        candidate = (
            int(base_seed)
            + _SEED_NAMESPACE[phase]
            + level * 100_003
            + serial * 101
        )
        result: list[int] = []
        while len(result) < count:
            while candidate in used or candidate in result:
                candidate += 1
            result.append(candidate)
            candidate += 1
        for seed in result:
            self.records.append(
                SeedRecord(suite_id, phase, level, seed, environment_id)
            )
        self._save()
        return tuple(result)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [LEDGER_HEADER]
        lines.extend(
            "|".join(
                (
                    record.suite_id,
                    record.phase,
                    str(record.level),
                    str(record.seed),
                    record.environment_id,
                )
            )
            for record in self.records
        )
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class StudyTrainConfig:
    suite_id: str = "variable-navigation"
    lesson_seed_count: int = 3
    lesson_repetitions: int = 3
    reduced_episodes: int = 4
    autonomous_episodes: int = 8
    refinement_episodes: int = 24
    refine_only: bool = False
    remediation_episodes: int = 40
    remediate_only: bool = False
    mastery_ratio: float = 0.75
    seed: int = 71
    render: bool = False
    render_delay: float = 0.0
    recall_limit: int = 192
    max_paths: int = 60000
    speed_mode: bool = False


@dataclass(frozen=True, slots=True)
class StudyTrainResult:
    level: int
    skill: str
    lesson: tuple[BenchmarkEpisode, ...]
    reduced: tuple[BenchmarkEpisode, ...]
    autonomous: tuple[BenchmarkEpisode, ...]
    mastered: bool
    next_level: int


@dataclass(frozen=True, slots=True)
class OracleResult:
    found: bool
    steps: int | None
    actions: tuple[str, ...]
    positions: tuple[tuple[int, int], ...]
    explored_states: int
    reason: str


@dataclass(frozen=True, slots=True)
class StudyTestConfig:
    suite_id: str = "variable-navigation"
    episodes: int = 10
    seed: int = 71
    oracle_max_states: int = 100000
    render: bool = False
    render_delay: float = 0.0
    recall_limit: int = 192
    max_paths: int = 60000
    speed_mode: bool = False
    test_level: int | None = None


@dataclass(frozen=True, slots=True)
class StudyTestEpisode:
    report: BenchmarkEpisode
    oracle: OracleResult
    extra_steps: int | None
    efficiency: float
    points: int


@dataclass(frozen=True, slots=True)
class StudyTestResult:
    level: int
    skill: str
    episodes: tuple[StudyTestEpisode, ...]
    model_unchanged: bool


class MiniGridStudyTrainer:
    def __init__(
        self,
        state_path: str | Path,
        log_path: str | Path,
        ledger_path: str | Path,
        config: StudyTrainConfig,
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        _validate_train_config(config)
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        ledger_file = Path(ledger_path)
        if self.state_path.exists() and not ledger_file.exists():
            raise FileNotFoundError(
                "Zum vorhandenen Trainingsmodell fehlt das NVB-Seed-Ledger: "
                f"{ledger_file}. Ohne dieses Protokoll wird das Training nicht "
                "fortgesetzt, weil alte Seeds sonst erneut auftreten koennten."
            )
        self.ledger = SeedLedger(ledger_file)
        self.config = config
        self.emit = emit or (lambda line: print(line, flush=True))
        self.benchmark = MiniGridBenchmark(
            self.state_path,
            self.log_path,
            _benchmark_config(config),
            emit=self.emit,
        )

    def run(self) -> StudyTrainResult:
        benchmark = self.benchmark
        level = (
            self._latest_mastered_level()
            if self.config.refine_only or self.config.remediate_only
            else benchmark.curriculum_level
        )
        if level is None:
            raise ValueError(
                "Eine reine Wegverfeinerung benoetigt mindestens eine bereits "
                "gemeisterte Curriculum-Stufe."
            )
        skill = benchmark.suite.skills[level]
        environments = benchmark.suite.curriculum[level]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        lesson: tuple[BenchmarkEpisode, ...] = ()
        reduced: tuple[BenchmarkEpisode, ...] = ()
        autonomous: tuple[BenchmarkEpisode, ...] = ()
        with self.log_path.open("a", encoding="utf-8", buffering=1) as log:
            self._line(log, "=" * 78)
            self._line(log, "NVB MINIGRID STUDY TRAIN 1")
            self._line(log, f"START | {datetime.now().astimezone().isoformat()}")
            self._line(
                log,
                f"CONFIG | suite={benchmark.suite.suite_id} | level={level + 1}"
                f"/{len(benchmark.suite.curriculum)} | skill={skill}"
                " | test_seeds_forbidden=1 | promotion=autonomous-only",
            )
            try:
                if self.config.remediate_only:
                    autonomous = self._new_seed_phase(
                        log,
                        phase="remediation",
                        level=level,
                        environments=environments,
                        episodes=self.config.remediation_episodes,
                        assistance="full",
                    )
                    mastered = True
                    next_level = benchmark.curriculum_level
                    benchmark.brain.save(self.state_path)
                    self._line(
                        log,
                        "REMEDIATION-SUMMARY"
                        f" | level={level + 1} | success="
                        f"{sum(report.success for report in autonomous)}"
                        f"/{len(autonomous)} | seeds=new"
                        " | oracle_used=0 | model_saved=1",
                    )
                    return StudyTrainResult(
                        level,
                        skill,
                        lesson,
                        reduced,
                        autonomous,
                        mastered,
                        next_level,
                    )
                if self.config.refine_only:
                    autonomous = self._new_seed_phase(
                        log,
                        phase="refinement",
                        level=level,
                        environments=environments,
                        episodes=self.config.refinement_episodes,
                        assistance="none",
                    )
                    mastered = True
                    next_level = benchmark.curriculum_level
                    benchmark.brain.save(self.state_path)
                    self._line(
                        log,
                        "REFINEMENT-SUMMARY"
                        f" | level={level + 1} | success="
                        f"{sum(report.success for report in autonomous)}"
                        f"/{len(autonomous)} | assistance=none"
                        " | oracle_used=0 | model_saved=1",
                    )
                    return StudyTrainResult(
                        level,
                        skill,
                        lesson,
                        reduced,
                        autonomous,
                        mastered,
                        next_level,
                    )
                if not self._phase_completed("lesson", skill):
                    lesson = self._lesson_phase(log, level, environments)
                    self._mark_phase_completed("lesson", skill)
                    benchmark.brain.save(self.state_path)
                else:
                    self._line(log, "PHASE-SKIPPED | phase=lesson | reason=already-shown")

                if not self._phase_completed("reduced", skill):
                    reduced = self._new_seed_phase(
                        log,
                        phase="reduced",
                        level=level,
                        environments=environments,
                        episodes=self.config.reduced_episodes,
                        assistance="reduced",
                    )
                    self._mark_phase_completed("reduced", skill)
                    benchmark.brain.save(self.state_path)
                else:
                    self._line(log, "PHASE-SKIPPED | phase=reduced | reason=already-faded")

                autonomous = self._new_seed_phase(
                    log,
                    phase="autonomous",
                    level=level,
                    environments=environments,
                    episodes=self.config.autonomous_episodes,
                    assistance="none",
                )
                required = math.ceil(
                    self.config.autonomous_episodes * self.config.mastery_ratio
                )
                mastered = sum(report.success for report in autonomous) >= required
                next_level = level
                if mastered:
                    self._store_mastered_level(level)
                    if level < len(benchmark.suite.curriculum) - 1:
                        next_level = level + 1
                        benchmark.curriculum_level = next_level
                        benchmark._store_curriculum_level(next_level)
                benchmark.brain.save(self.state_path)
                self._line(
                    log,
                    "TRAIN-SUMMARY"
                    f" | level={level + 1} | autonomous_success="
                    f"{sum(report.success for report in autonomous)}/{len(autonomous)}"
                    f" | required={required} | mastered={int(mastered)}"
                    f" | next_level={next_level + 1} | model_saved=1",
                )
            except KeyboardInterrupt:
                benchmark.brain.save(self.state_path)
                self._line(log, "STOPPED | reason=user | model_saved=1")
                raise
            finally:
                self._line(log, f"END | {datetime.now().astimezone().isoformat()}")
        return StudyTrainResult(
            level, skill, lesson, reduced, autonomous, mastered, next_level
        )

    def _lesson_phase(
        self, log, level: int, environments: tuple[str, ...]
    ) -> tuple[BenchmarkEpisode, ...]:
        reports: list[BenchmarkEpisode] = []
        self._line(
            log,
            f"PHASE | lesson | fixed_seeds={self.config.lesson_seed_count}"
            f" | repetitions={self.config.lesson_repetitions} | assistance=full",
        )
        for env_index, environment_id in enumerate(environments):
            seeds = self.ledger.allocate(
                suite_id=self.config.suite_id,
                phase="lesson",
                level=level,
                environment_id=environment_id,
                count=self.config.lesson_seed_count,
                base_seed=self.config.seed + env_index * 1009,
            )
            for seed in seeds:
                for _ in range(self.config.lesson_repetitions):
                    reports.append(
                        self._episode(
                            log,
                            "lesson",
                            len(reports) + 1,
                            environment_id,
                            seed,
                            level,
                            assistance="full",
                            restricted_actions=True,
                        )
                    )
        return tuple(reports)

    def _new_seed_phase(
        self,
        log,
        *,
        phase: str,
        level: int,
        environments: tuple[str, ...],
        episodes: int,
        assistance: str,
    ) -> tuple[BenchmarkEpisode, ...]:
        self._line(
            log,
            f"PHASE | {phase} | episodes={episodes} | assistance={assistance}"
            " | actions=all | seeds=new",
        )
        reports: list[BenchmarkEpisode] = []
        for index in range(episodes):
            environment_id = environments[index % len(environments)]
            seed = self.ledger.allocate(
                suite_id=self.config.suite_id,
                phase=phase,
                level=level,
                environment_id=environment_id,
                count=1,
                base_seed=self.config.seed,
            )[0]
            reports.append(
                self._episode(
                    log,
                    phase,
                    index + 1,
                    environment_id,
                    seed,
                    level,
                    assistance=assistance,
                    restricted_actions=False,
                )
            )
        return tuple(reports)

    def _episode(
        self,
        log,
        phase: str,
        index: int,
        environment_id: str,
        seed: int,
        level: int,
        *,
        assistance: str,
        restricted_actions: bool,
    ) -> BenchmarkEpisode:
        actions = (
            self.benchmark._actions_for(environment_id)
            if restricted_actions
            else self.benchmark.suite.actions
        )
        environment = make_minigrid_environment(
            environment_id,
            seed=seed,
            render=self.config.render,
            render_delay=self.config.render_delay if self.config.render else 0.0,
            actions=actions,
            assistance=assistance,
        )
        try:
            report = self.benchmark._run_episode(
                environment,
                phase,
                index,
                environment_id,
                seed,
                level,
                learn=True,
            )
        finally:
            environment.close()
        self.benchmark._episode_line(log, report, "phase")
        self.benchmark._thought_lines(log, report)
        return report

    def _phase_marker(self, phase: str, skill: str) -> str:
        return (
            f"study:{self.config.suite_id}:phase:{phase}:"
            + skill.encode("utf-8").hex()
        )

    def _phase_completed(self, phase: str, skill: str) -> bool:
        return self._phase_marker(phase, skill) in self.benchmark.brain.neurons

    def _mark_phase_completed(self, phase: str, skill: str) -> None:
        neuron_id = self._phase_marker(phase, skill)
        if neuron_id not in self.benchmark.brain.neurons:
            self.benchmark.brain.add_neuron(
                neuron_id,
                labels={"study", "phase_complete", phase, f"skill:{skill}"},
            )

    def _store_mastered_level(self, level: int) -> None:
        prefix = f"study:{self.config.suite_id}:mastered-level:"
        for neuron_id in tuple(self.benchmark.brain.neurons):
            if neuron_id.startswith(prefix):
                self.benchmark.brain.remove_neuron(neuron_id)
        self.benchmark.brain.add_neuron(
            f"{prefix}{level}",
            labels={"study", "mastered", f"level:{level}"},
        )

    def _latest_mastered_level(self) -> int | None:
        prefix = f"study:{self.config.suite_id}:mastered-level:"
        levels: list[int] = []
        for neuron_id in self.benchmark.brain.neurons:
            if not neuron_id.startswith(prefix):
                continue
            try:
                levels.append(int(neuron_id[len(prefix) :]))
            except ValueError:
                continue
        return max(levels) if levels else None

    def _line(self, log, line: str) -> None:
        log.write(line + "\n")
        self.emit(line)


class MiniGridStudyTester:
    def __init__(
        self,
        state_path: str | Path,
        log_path: str | Path,
        ledger_path: str | Path,
        config: StudyTestConfig,
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        _validate_test_config(config)
        self.state_path = Path(state_path)
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"Kein trainiertes NVB-Modell vorhanden: {self.state_path}"
            )
        self.log_path = Path(log_path)
        ledger_file = Path(ledger_path)
        if not ledger_file.exists():
            raise FileNotFoundError(
                "Der Test wird ohne das zugehoerige NVB-Seed-Ledger verweigert: "
                f"{ledger_file}"
            )
        self.ledger = SeedLedger(ledger_file)
        if not any(
            record.suite_id == config.suite_id
            and record.phase in {"lesson", "reduced", "autonomous"}
            for record in self.ledger.records
        ):
            raise ValueError(
                "Das NVB-Seed-Ledger enthaelt fuer diese Testsuite keine "
                "Trainings-Seeds. Zuerst muss minigrid-train ausgefuehrt werden."
            )
        self.config = config
        self.emit = emit or (lambda line: print(line, flush=True))
        self.benchmark = MiniGridBenchmark(
            self.state_path,
            self.log_path,
            _benchmark_config(config),
            emit=self.emit,
        )

    def run(self) -> StudyTestResult:
        before_hash = _file_hash(self.state_path)
        level = self._tested_level()
        skill = self.benchmark.suite.skills[level]
        environments = self.benchmark.suite.curriculum[level]
        results: list[StudyTestEpisode] = []
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", buffering=1) as log:
            self._line(log, "=" * 78)
            self._line(log, "NVB MINIGRID STUDY TEST 1")
            self._line(log, f"START | {datetime.now().astimezone().isoformat()}")
            self._line(
                log,
                f"CONFIG | suite={self.config.suite_id} | level={level + 1}"
                f" | skill={skill} | learning=locked | assistance=none"
                " | seeds=test-only | oracle=isolated",
            )
            for index in range(self.config.episodes):
                environment_id = environments[index % len(environments)]
                seed = self.ledger.allocate(
                    suite_id=self.config.suite_id,
                    phase="test",
                    level=level,
                    environment_id=environment_id,
                    count=1,
                    base_seed=self.config.seed,
                )[0]
                oracle = compute_optimal_path(
                    environment_id,
                    seed=seed,
                    actions=self.benchmark.suite.actions,
                    max_states=self.config.oracle_max_states,
                )
                environment = make_minigrid_environment(
                    environment_id,
                    seed=seed,
                    render=self.config.render,
                    render_delay=(
                        self.config.render_delay if self.config.render else 0.0
                    ),
                    actions=self.benchmark.suite.actions,
                    assistance="none",
                )
                try:
                    report = self.benchmark._run_episode(
                        environment,
                        "test",
                        index + 1,
                        environment_id,
                        seed,
                        level,
                        learn=False,
                    )
                finally:
                    environment.close()
                result = _score_episode(report, oracle)
                results.append(result)
                self._test_line(log, result, self.config.episodes)
                self.benchmark._thought_lines(log, report)
            after_hash = _file_hash(self.state_path)
            unchanged = before_hash == after_hash
            self._summary(log, results, unchanged)
            self._line(log, f"END | {datetime.now().astimezone().isoformat()}")
        if not unchanged:
            raise RuntimeError("Testmodus hat die Modelldatei unerwartet veraendert")
        return StudyTestResult(level, skill, tuple(results), unchanged)

    def _tested_level(self) -> int:
        if self.config.test_level is not None:
            if not 0 <= self.config.test_level < len(self.benchmark.suite.curriculum):
                raise ValueError("Die angeforderte Teststufe liegt ausserhalb der Suite")
            return self.config.test_level
        prefix = f"study:{self.config.suite_id}:mastered-level:"
        levels: list[int] = []
        for neuron_id in self.benchmark.brain.neurons:
            if neuron_id.startswith(prefix):
                try:
                    levels.append(int(neuron_id[len(prefix) :]))
                except ValueError:
                    continue
        return max(levels, default=0)

    def _test_line(
        self, log, result: StudyTestEpisode, total: int
    ) -> None:
        report = result.report
        ideal = result.oracle
        self._line(
            log,
            "TEST-EPISODE"
            f" | progress={report.index}/{total} | env={report.environment_id}"
            f" | seed={report.seed} | success={int(report.success)}"
            f" | actual_steps={report.steps}"
            f" | ideal_steps={ideal.steps if ideal.steps is not None else 'unavailable'}"
            f" | extra_steps={result.extra_steps if result.extra_steps is not None else 'unavailable'}"
            f" | efficiency={result.efficiency:.6f} | points={result.points}"
            f" | oracle_states={ideal.explored_states} | oracle={ideal.reason}"
            f" | ideal_actions={','.join(ideal.actions) or '-'}"
            f" | actual_actions={','.join(report.action_sequence) or '-'}"
            f" | ideal_positions={_positions_text(ideal.positions)}"
            f" | actual_positions={_positions_text(report.position_sequence)}",
        )

    def _summary(
        self, log, results: list[StudyTestEpisode], unchanged: bool
    ) -> None:
        successes = sum(result.report.success for result in results)
        mean_efficiency = (
            sum(result.efficiency for result in results) / len(results)
            if results
            else 0.0
        )
        mean_points = (
            sum(result.points for result in results) / len(results)
            if results
            else 0.0
        )
        self._line(
            log,
            "TEST-SUMMARY"
            f" | success={successes}/{len(results)}"
            f" | mean_efficiency={mean_efficiency:.6f}"
            f" | mean_points={mean_points:.2f}"
            f" | model_unchanged={int(unchanged)}",
        )

    def _line(self, log, line: str) -> None:
        log.write(line + "\n")
        self.emit(line)


def compute_optimal_path(
    environment_id: str,
    *,
    seed: int,
    actions: Iterable[str],
    max_states: int = 100000,
) -> OracleResult:
    """Berechnet per Weltklon den kuerzesten Erfolgsweg, isoliert vom NVB."""

    adapter = make_minigrid_environment(
        environment_id,
        seed=seed,
        render=False,
        actions=tuple(actions),
        assistance="none",
    )
    try:
        adapter.reset()
        root = copy.deepcopy(adapter.environment)
        action_codes = adapter.action_codes()
    finally:
        adapter.close()
    allowed = tuple(
        (name, code)
        for name, code in action_codes.items()
        if name not in {"done"}
    )
    start_position = _agent_position(root)
    start_positions = (start_position,) if start_position is not None else ()
    queue = deque([(root, (), start_positions)])
    visited = {_oracle_fingerprint(root)}
    while queue and len(visited) <= max_states:
        current, path, positions = queue.popleft()
        for name, code in allowed:
            child = copy.deepcopy(current)
            result = child.step(code)
            if len(result) == 5:
                _, reward, terminated, truncated, _ = result
            else:
                _, reward, done, _ = result
                terminated, truncated = bool(done), False
            child_path = path + (name,)
            position = _agent_position(child)
            child_positions = positions + ((position,) if position is not None else ())
            if float(reward) > 0.0:
                return OracleResult(
                    True,
                    len(child_path),
                    child_path,
                    child_positions,
                    len(visited),
                    "optimal-found",
                )
            if terminated or truncated:
                continue
            fingerprint = _oracle_fingerprint(child)
            if fingerprint in visited:
                continue
            visited.add(fingerprint)
            queue.append((child, child_path, child_positions))
    reason = "state-limit" if len(visited) > max_states else "no-success-path"
    return OracleResult(False, None, (), start_positions, len(visited), reason)


def _oracle_fingerprint(environment: object) -> tuple[object, ...]:
    base = getattr(environment, "unwrapped", environment)
    position = _agent_position(environment)
    direction = int(getattr(base, "agent_dir", -1))
    carrying = getattr(base, "carrying", None)
    carry_state = (
        getattr(carrying, "type", None),
        getattr(carrying, "color", None),
    )
    grid = getattr(base, "grid", None)
    encode = getattr(grid, "encode", None)
    encoded = encode() if callable(encode) else repr(grid)
    tobytes = getattr(encoded, "tobytes", None)
    grid_state = tobytes() if callable(tobytes) else repr(encoded)
    random = getattr(base, "np_random", None)
    generator = getattr(random, "bit_generator", None)
    random_state = repr(getattr(generator, "state", None))
    return position, direction, carry_state, grid_state, random_state


def _agent_position(environment: object) -> tuple[int, int] | None:
    base = getattr(environment, "unwrapped", environment)
    raw = getattr(base, "agent_pos", None)
    if raw is None:
        return None
    try:
        return int(raw[0]), int(raw[1])
    except (TypeError, ValueError, IndexError):
        return None


def _score_episode(
    report: BenchmarkEpisode, oracle: OracleResult
) -> StudyTestEpisode:
    if not report.success or oracle.steps is None or report.steps <= 0:
        return StudyTestEpisode(report, oracle, None, 0.0, 0)
    efficiency = min(1.0, oracle.steps / report.steps)
    return StudyTestEpisode(
        report,
        oracle,
        max(0, report.steps - oracle.steps),
        efficiency,
        round(1000 * efficiency),
    )


def _benchmark_config(config: StudyTrainConfig | StudyTestConfig) -> BenchmarkConfig:
    return BenchmarkConfig(
        suite_id=config.suite_id,
        training_episodes=1,
        evaluation_episodes=1,
        seed=config.seed,
        render=config.render and not config.speed_mode,
        render_delay=0.0 if config.speed_mode else config.render_delay,
        checkpoint_interval=1,
        recall_limit=config.recall_limit,
        max_paths=config.max_paths,
        speed_mode=config.speed_mode,
    )


def _validate_train_config(config: StudyTrainConfig) -> None:
    if config.lesson_seed_count <= 0 or config.lesson_repetitions <= 0:
        raise ValueError("Lehr-Seeds und Wiederholungen muessen positiv sein")
    if (
        config.reduced_episodes <= 0
        or config.autonomous_episodes <= 0
        or config.refinement_episodes <= 0
        or config.remediation_episodes <= 0
    ):
        raise ValueError("Trainingsphasen muessen positiv sein")
    if config.refine_only and config.remediate_only:
        raise ValueError("refine_only und remediate_only schliessen sich aus")
    if not 0.0 < config.mastery_ratio <= 1.0:
        raise ValueError("mastery_ratio muss zwischen 0 und 1 liegen")


def _validate_test_config(config: StudyTestConfig) -> None:
    if config.episodes <= 0 or config.oracle_max_states <= 0:
        raise ValueError("Testfolgen und Oracle-Grenze muessen positiv sein")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positions_text(positions: Iterable[tuple[int, int]]) -> str:
    return ">".join(f"{x},{y}" for x, y in positions) or "-"
