"""Auslagerung inaktiver NVB-Neuronen in projektnative binaere Seiten."""

from __future__ import annotations

import heapq
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

from .brain import NVBBrain
from .material import MaterialArchive, MaterialUnit, concept_signature, signature_similarity
from .nvb_format import (
    NVBFormatError,
    decode_connection,
    decode_virtual_neuron,
    encode_connection,
    encode_virtual_neuron,
)


PAGE_MAGIC = b"NVBPAGE\x1a"
PAGE_MAJOR = 1
PAGE_MINOR = 0
PAGE_HEADER = struct.Struct("<8sHHQ")
RECORD_HEADER = struct.Struct("<4sQQQQII")
PAYLOAD_HEADER = struct.Struct("<II")
LENGTH = struct.Struct("<I")
RECORD_TAG = b"PAGE"
MAX_PAGE_SIZE = 64 * 1024 * 1024


class PageFormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PageMatch:
    unit_id: int
    score: float


@dataclass(frozen=True, slots=True)
class _PageEntry:
    generation: int
    unit_id: int
    signature_low: int
    signature_high: int
    payload_offset: int
    payload_length: int
    checksum: int


class NeuralPageStore:
    """Haelt nur Seitenmetadaten im RAM und Neuronenzustaende auf Platte."""

    def __init__(self, path: str | Path, archive_fingerprint: int) -> None:
        self.path = Path(path)
        if self.path.suffix.lower() != ".nvbp":
            raise ValueError("Ein Neuronenseitenspeicher muss .nvbp verwenden")
        self.archive_fingerprint = archive_fingerprint
        self._index: dict[int, _PageEntry] = {}
        self._record_count = 0
        self._next_generation = 1
        if self.path.exists():
            self._scan()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(
                PAGE_HEADER.pack(
                    PAGE_MAGIC, PAGE_MAJOR, PAGE_MINOR, archive_fingerprint
                )
            )

    @property
    def page_count(self) -> int:
        return len(self._index)

    def contains(self, unit_id: int) -> bool:
        return unit_id in self._index

    def unit_ids(self, *, limit: int | None = None) -> tuple[int, ...]:
        ids = sorted(self._index)
        if limit is not None:
            ids = ids[: max(0, limit)]
        return tuple(ids)

    def search(self, query: str, *, limit: int = 6) -> tuple[PageMatch, ...]:
        if limit <= 0:
            return ()
        signature = concept_signature(query)
        best: list[tuple[float, int]] = []
        for entry in self._index.values():
            score = signature_similarity(
                signature, (entry.signature_low, entry.signature_high)
            )
            candidate = (score, -entry.unit_id)
            if len(best) < limit:
                heapq.heappush(best, candidate)
            elif candidate > best[0]:
                heapq.heapreplace(best, candidate)
        return tuple(
            PageMatch(-negative_id, score)
            for score, negative_id in sorted(best, key=lambda item: (-item[0], -item[1]))
        )

    def store_episode(
        self,
        brain: NVBBrain,
        unit: MaterialUnit,
        *,
        evict: bool = True,
    ) -> bool:
        from .reasoning import task_neuron_id

        neuron_id = task_neuron_id(self.archive_fingerprint, unit.unit_id)
        if neuron_id not in brain.neurons:
            return False
        signature = concept_signature(f"{unit.text} {unit.expected} {unit.context}")
        self._append(brain, neuron_id, unit.unit_id, signature)
        if evict:
            brain.remove_neuron(neuron_id)
        self._maybe_compact()
        return True

    def save_and_evict(self, brain: NVBBrain, unit_id: int) -> bool:
        from .reasoning import task_neuron_id

        entry = self._index.get(unit_id)
        neuron_id = task_neuron_id(self.archive_fingerprint, unit_id)
        if entry is None or neuron_id not in brain.neurons:
            return False
        self._append(
            brain,
            neuron_id,
            unit_id,
            (entry.signature_low, entry.signature_high),
        )
        brain.remove_neuron(neuron_id)
        self._maybe_compact()
        return True

    def load_episode(self, brain: NVBBrain, unit_id: int) -> str:
        from .reasoning import task_neuron_id

        expected_id = task_neuron_id(self.archive_fingerprint, unit_id)
        if expected_id in brain.neurons:
            return expected_id
        entry = self._index.get(unit_id)
        if entry is None:
            raise KeyError(f"Unbekannte Neuronenseite: {unit_id}")
        payload = self._read_payload(entry)
        neuron, connections = _decode_payload(payload)
        if neuron.neuron_id != expected_id or "task_episode" not in neuron.labels:
            raise PageFormatError("Neuronenseite enthaelt einen falschen Auftragskern")
        brain.neurons[neuron.neuron_id] = neuron
        try:
            for connection in connections:
                if connection.source not in brain.neurons or connection.target not in brain.neurons:
                    raise PageFormatError(
                        "Neuronenseite verweist auf einen nicht aktiven Randknoten"
                    )
                if connection.key not in brain.connections:
                    brain.connections[connection.key] = connection
        except Exception:
            brain.remove_neuron(neuron.neuron_id)
            raise
        return neuron.neuron_id

    def consolidate_active(
        self, brain: NVBBrain, archive: MaterialArchive
    ) -> int:
        prefix = f"task:{self.archive_fingerprint:016x}:"
        unit_ids: list[int] = []
        for neuron_id, neuron in tuple(brain.neurons.items()):
            if "task_episode" not in neuron.labels or not neuron_id.startswith(prefix):
                continue
            try:
                unit_ids.append(int(neuron_id[len(prefix) :]))
            except ValueError:
                continue
        stored = 0
        for unit_id in unit_ids:
            unit = archive.read_unit_id(unit_id)
            stored += int(self.store_episode(brain, unit, evict=True))
        return stored

    def compact(self) -> None:
        temporary = self.path.with_suffix(".nvbp.tmp")
        with temporary.open("wb") as output, self.path.open("rb") as source:
            output.write(
                PAGE_HEADER.pack(
                    PAGE_MAGIC,
                    PAGE_MAJOR,
                    PAGE_MINOR,
                    self.archive_fingerprint,
                )
            )
            for entry in sorted(self._index.values(), key=lambda item: item.unit_id):
                source.seek(entry.payload_offset)
                payload = source.read(entry.payload_length)
                output.write(
                    RECORD_HEADER.pack(
                        RECORD_TAG,
                        entry.generation,
                        entry.unit_id,
                        entry.signature_low,
                        entry.signature_high,
                        entry.payload_length,
                        entry.checksum,
                    )
                )
                output.write(payload)
        temporary.replace(self.path)
        self._scan()

    def _append(
        self,
        brain: NVBBrain,
        neuron_id: str,
        unit_id: int,
        signature: tuple[int, int],
    ) -> None:
        neuron = brain.neurons[neuron_id]
        connections = sorted(
            (
                connection
                for connection in brain.connections.values()
                if connection.source == neuron_id or connection.target == neuron_id
            ),
            key=lambda connection: connection.key,
        )
        payload = _encode_payload(neuron, connections)
        if len(payload) > MAX_PAGE_SIZE:
            raise ValueError("Neuronenseite ueberschreitet die Sicherheitsgrenze")
        generation = self._next_generation
        checksum = zlib.crc32(payload) & 0xFFFFFFFF
        with self.path.open("ab") as handle:
            header_offset = handle.tell()
            handle.write(
                RECORD_HEADER.pack(
                    RECORD_TAG,
                    generation,
                    unit_id,
                    signature[0],
                    signature[1],
                    len(payload),
                    checksum,
                )
            )
            handle.write(payload)
        self._index[unit_id] = _PageEntry(
            generation,
            unit_id,
            signature[0],
            signature[1],
            header_offset + RECORD_HEADER.size,
            len(payload),
            checksum,
        )
        self._record_count += 1
        self._next_generation += 1

    def _read_payload(self, entry: _PageEntry) -> bytes:
        with self.path.open("rb") as handle:
            handle.seek(entry.payload_offset)
            payload = handle.read(entry.payload_length)
        if len(payload) != entry.payload_length:
            raise PageFormatError("Abgeschnittene Neuronenseite")
        if zlib.crc32(payload) & 0xFFFFFFFF != entry.checksum:
            raise PageFormatError("Pruefsumme einer Neuronenseite stimmt nicht")
        return payload

    def _scan(self) -> None:
        self._index.clear()
        self._record_count = 0
        size = self.path.stat().st_size
        with self.path.open("rb") as handle:
            raw = handle.read(PAGE_HEADER.size)
            if len(raw) != PAGE_HEADER.size:
                raise PageFormatError("Unvollstaendiger NVBP-Kopf")
            magic, major, minor, fingerprint = PAGE_HEADER.unpack(raw)
            if magic != PAGE_MAGIC:
                raise PageFormatError("Unbekannte NVBP-Kennung")
            if major != PAGE_MAJOR or minor > PAGE_MINOR:
                raise PageFormatError("Nicht unterstuetzte NVBP-Version")
            if fingerprint != self.archive_fingerprint:
                raise PageFormatError("Neuronenseiten gehoeren zu einem anderen Archiv")
            generation_max = 0
            while handle.tell() < size:
                raw = handle.read(RECORD_HEADER.size)
                if len(raw) != RECORD_HEADER.size:
                    raise PageFormatError("Abgeschnittener NVBP-Eintrag")
                tag, generation, unit_id, low, high, length, checksum = RECORD_HEADER.unpack(raw)
                if tag != RECORD_TAG or length > MAX_PAGE_SIZE:
                    raise PageFormatError("Ungueltiger NVBP-Eintrag")
                payload_offset = handle.tell()
                if payload_offset + length > size:
                    raise PageFormatError("Neuronenseite liegt ausserhalb der Datei")
                handle.seek(length, 1)
                entry = _PageEntry(
                    generation, unit_id, low, high, payload_offset, length, checksum
                )
                current = self._index.get(unit_id)
                if current is None or generation > current.generation:
                    self._index[unit_id] = entry
                self._record_count += 1
                generation_max = max(generation_max, generation)
        self._next_generation = generation_max + 1

    def _maybe_compact(self) -> None:
        if self._record_count > max(32, len(self._index) * 3):
            self.compact()


def _encode_payload(neuron, connections) -> bytes:
    neuron_data = encode_virtual_neuron(neuron)
    parts = [PAYLOAD_HEADER.pack(len(neuron_data), len(connections)), neuron_data]
    for connection in connections:
        data = encode_connection(connection)
        parts.extend((LENGTH.pack(len(data)), data))
    return b"".join(parts)


def _decode_payload(payload: bytes):
    if len(payload) < PAYLOAD_HEADER.size:
        raise PageFormatError("Ungueltige Neuronenseite")
    neuron_length, connection_count = PAYLOAD_HEADER.unpack_from(payload)
    cursor = PAYLOAD_HEADER.size
    end = cursor + neuron_length
    if end > len(payload):
        raise PageFormatError("Ungueltige Neuronenlaenge")
    try:
        neuron = decode_virtual_neuron(payload[cursor:end])
        cursor = end
        connections = []
        for _ in range(connection_count):
            if cursor + LENGTH.size > len(payload):
                raise PageFormatError("Abgeschnittene Verbindungslaenge")
            length = LENGTH.unpack_from(payload, cursor)[0]
            cursor += LENGTH.size
            end = cursor + length
            if end > len(payload):
                raise PageFormatError("Abgeschnittene Verbindung")
            connections.append(decode_connection(payload[cursor:end]))
            cursor = end
    except NVBFormatError as error:
        raise PageFormatError(str(error)) from error
    if cursor != len(payload):
        raise PageFormatError("Ueberzaehlige Daten in Neuronenseite")
    return neuron, tuple(connections)
