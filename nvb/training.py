"""Intervalllernen ohne Epochen, Gesamtdatensatz oder globalen Loss."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .brain import NVBBrain
from .language import LanguageExperience, LanguageLearner
from .material import MaterialArchive, MaterialKind, MaterialUnit
from .reasoning import TaskLearner
from .semantic import SemanticMemory

if TYPE_CHECKING:
    from .paging import NeuralPageStore


TRAIN_MAGIC = b"NVBTRN1\x1a"
TRAIN_MAJOR = 1
TRAIN_MINOR = 0
TRAIN_BODY = struct.Struct("<8sHHQQQQQ")
TRAIN_FILE = struct.Struct("<8sHHQQQQQI")


class TrainingStateError(ValueError):
    pass


@dataclass(slots=True)
class TrainingState:
    archive_fingerprint: int = 0
    cursor: int = 0
    intervals: int = 0
    sequential_units_seen: int = 0
    recalled_units_seen: int = 0

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        if destination.suffix.lower() != ".nvbt":
            raise ValueError("Ein Trainingscursor muss die Endung .nvbt besitzen")
        body = TRAIN_BODY.pack(
            TRAIN_MAGIC,
            TRAIN_MAJOR,
            TRAIN_MINOR,
            self.archive_fingerprint,
            self.cursor,
            self.intervals,
            self.sequential_units_seen,
            self.recalled_units_seen,
        )
        checksum = zlib.crc32(body) & 0xFFFFFFFF
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(body + struct.pack("<I", checksum))
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "TrainingState":
        source = Path(path)
        if source.suffix.lower() != ".nvbt":
            raise ValueError("Ein Trainingscursor muss die Endung .nvbt besitzen")
        raw = source.read_bytes()
        if len(raw) != TRAIN_FILE.size:
            raise TrainingStateError("Ungueltige NVBT-Laenge")
        unpacked = TRAIN_FILE.unpack(raw)
        magic, major, minor = unpacked[:3]
        if magic != TRAIN_MAGIC:
            raise TrainingStateError("Unbekannte NVBT-Kennung")
        if major != TRAIN_MAJOR or minor > TRAIN_MINOR:
            raise TrainingStateError("Nicht unterstuetzte NVBT-Version")
        if zlib.crc32(raw[:-4]) & 0xFFFFFFFF != unpacked[-1]:
            raise TrainingStateError("NVBT-Pruefsumme stimmt nicht")
        return cls(*unpacked[3:-1])


@dataclass(frozen=True, slots=True)
class IntervalReport:
    interval: int
    cursor: int
    archive_units: int
    sequential_units: int
    recalled_units: int
    new_neurons: int
    new_connections: int
    local_novelty: float
    knowledge_query: str
    exhausted: bool
    paged_episodes: int = 0
    active_task_episodes: int = 0


class StreamTrainer:
    """Fuehrt nur eine begrenzte Menge vorbereiteter Erfahrungen je Ruf zu."""

    def __init__(
        self,
        brain: NVBBrain,
        archive: MaterialArchive,
        state: TrainingState | None = None,
        page_store: "NeuralPageStore | None" = None,
    ) -> None:
        self.brain = brain
        self.archive = archive
        self.page_store = page_store
        self.state = state or TrainingState()
        if self.state.archive_fingerprint not in (0, archive.fingerprint):
            raise TrainingStateError(
                "Der Trainingscursor gehoert zu einem anderen NVBA-Archiv"
            )
        if self.state.cursor > archive.count:
            raise TrainingStateError("Der Trainingscursor liegt hinter dem Archivende")
        self.state.archive_fingerprint = archive.fingerprint
        self.language = LanguageLearner(brain)
        self.tasks = TaskLearner(brain, archive.fingerprint, page_store)
        self.semantic = SemanticMemory(brain)
        if self.page_store is not None:
            self.page_store.consolidate_active(self.brain, self.archive)

    def run_interval(
        self,
        *,
        sequential_limit: int = 16,
        recall_limit: int = 3,
    ) -> IntervalReport:
        if sequential_limit < 0 or recall_limit < 0:
            raise ValueError("Intervallgrenzen duerfen nicht negativ sein")
        old_neurons = len(self.brain.neurons)
        old_connections = len(self.brain.connections)
        start = self.state.cursor
        sequential = tuple(
            self.archive.iter_units(start, limit=sequential_limit)
        )
        # Die Liste ist absichtlich auf sequential_limit begrenzt. Sie ist der
        # aktuelle Erfahrungsraum, niemals der Gesamtdatensatz.
        for unit in sequential:
            self._observe(unit)
        self.state.cursor += len(sequential)
        self.state.sequential_units_seen += len(sequential)

        knowledge_query = self._knowledge_query()
        recalled = 0
        current_ids = {unit.unit_id for unit in sequential}
        if recall_limit and knowledge_query:
            for match in self.archive.retrieve(
                knowledge_query,
                limit=recall_limit + len(current_ids),
                scan_start=0,
                scan_limit=self.state.cursor,
            ):
                if match.unit.unit_id in current_ids:
                    continue
                self._observe(match.unit)
                recalled += 1
                if recalled >= recall_limit:
                    break
        self.state.recalled_units_seen += recalled
        self.state.intervals += 1
        novelty = self._local_novelty()
        return IntervalReport(
            interval=self.state.intervals,
            cursor=self.state.cursor,
            archive_units=self.archive.count,
            sequential_units=len(sequential),
            recalled_units=recalled,
            new_neurons=len(self.brain.neurons) - old_neurons,
            new_connections=len(self.brain.connections) - old_connections,
            local_novelty=novelty,
            knowledge_query=knowledge_query,
            exhausted=self.state.cursor >= self.archive.count,
            paged_episodes=(self.page_store.page_count if self.page_store else 0),
            active_task_episodes=sum(
                "task_episode" in neuron.labels
                for neuron in self.brain.neurons.values()
            ),
        )

    def save(self, brain_path: str | Path, cursor_path: str | Path) -> None:
        self.brain.save(brain_path)
        self.state.save(cursor_path)

    def _observe(self, unit: MaterialUnit) -> None:
        if unit.kind == MaterialKind.TASK:
            self.tasks.observe(unit)
            return
        sensations = tuple(
            part.strip() for part in unit.context.split(",") if part.strip()
        )
        self.language.observe(LanguageExperience(unit.text, sensations))
        self.semantic.observe(unit.text)

    def _knowledge_query(self) -> str:
        candidates: list[tuple[float, str]] = []
        for neuron_id, neuron in self.brain.neurons.items():
            if "word" not in neuron.labels or "generated" in neuron.labels:
                continue
            pressure = neuron.state.plastic_pressure + abs(neuron.state.surprise)
            candidates.append((pressure, neuron_id.removeprefix("word:")))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return " ".join(token for pressure, token in candidates[:6] if pressure > 0.01)

    def _local_novelty(self) -> float:
        active = [
            neuron.state.plastic_pressure
            for neuron in self.brain.neurons.values()
            if neuron.state.age > 0
        ]
        return sum(active) / len(active) if active else 0.0
