"""Streambares, projektnatives Trainingsarchiv fuer NVB.

``.nvba`` ist weder JSON noch eine Datenbank. Das Format besteht aus einem
kleinen Kopf, fortlaufenden Materialkapseln und einem festen binaeren Index am
Dateiende. Der Index wird Eintrag fuer Eintrag gelesen; nur die wenigen besten
Treffer werden anschliessend aus der Datei geholt.
"""

from __future__ import annotations

import heapq
import struct
import tempfile
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator

from .language import tokenize


MAGIC = b"NVBMAT1\x1a"
VERSION_MAJOR = 1
VERSION_MINOR = 0
HEADER = struct.Struct("<8sHHQQQ")
INDEX = struct.Struct("<QIB3xQQQI")
LENGTHS = struct.Struct("<III")
MAX_FIELD_BYTES = 16 * 1024 * 1024


class MaterialFormatError(ValueError):
    """Eine NVBA-Datei ist beschaedigt oder inkompatibel."""


class MaterialKind(IntEnum):
    TEXT = 1
    TASK = 2


@dataclass(frozen=True, slots=True)
class MaterialUnit:
    unit_id: int
    kind: MaterialKind
    text: str
    expected: str = ""
    context: str = ""


@dataclass(frozen=True, slots=True)
class MaterialMatch:
    score: float
    unit: MaterialUnit


@dataclass(frozen=True, slots=True)
class _IndexEntry:
    offset: int
    length: int
    kind: MaterialKind
    signature_low: int
    signature_high: int
    unit_id: int
    checksum: int


def _fnv1a64(data: bytes, seed: int = 0xCBF29CE484222325) -> int:
    value = seed
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def concept_signature(text: str) -> tuple[int, int]:
    """Erzeugt eine eigene kompakte 128-Bit-Begriffsspur."""

    low = 0
    high = 0
    for token in set(tokenize(text)):
        raw = token.encode("utf-8")
        first = _fnv1a64(raw)
        second = _fnv1a64(raw, 0x84222325CBF29CE4)
        for value in (first, second):
            bit = value & 127
            if bit < 64:
                low |= 1 << bit
            else:
                high |= 1 << (bit - 64)
    return low, high


def signature_similarity(
    first: tuple[int, int], second: tuple[int, int]
) -> float:
    intersection = (first[0] & second[0]).bit_count() + (
        first[1] & second[1]
    ).bit_count()
    union = (first[0] | second[0]).bit_count() + (
        first[1] | second[1]
    ).bit_count()
    return intersection / union if union else 0.0


def split_sentences(text: str) -> tuple[str, ...]:
    """Kleine eigene Satzsegmentierung ohne NLP-Bibliothek."""

    result: list[str] = []
    current: list[str] = []
    for character in text:
        if character in "\r\n":
            character = " "
        current.append(character)
        if character in ".!?":
            sentence = "".join(current).strip()
            if tokenize(sentence):
                result.append(sentence)
            current.clear()
    sentence = "".join(current).strip()
    if tokenize(sentence):
        result.append(sentence)
    return tuple(result)


def source_units(lines: Iterable[str]) -> Iterator[MaterialUnit]:
    """Liest das einfache NVB-Quellformat fortlaufend.

    ``TASK<TAB>Auftrag<TAB>erwartete Erfahrung`` legt eine Auftragserfahrung
    an. ``TEXT<TAB>...`` und alle nicht markierten Zeilen werden automatisch in
    Textkapseln zerlegt. Kommentare beginnen mit ``#``.
    """

    unit_id = 0
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        marker = fields[0].upper()
        if marker == "TASK":
            if len(fields) < 3 or not fields[1].strip() or not fields[2].strip():
                raise ValueError(
                    "TASK benoetigt Auftrag und erwartete Erfahrung, getrennt durch Tabs"
                )
            context = fields[3].strip() if len(fields) > 3 else ""
            yield MaterialUnit(
                unit_id, MaterialKind.TASK, fields[1].strip(), fields[2].strip(), context
            )
            unit_id += 1
            continue
        content = "\t".join(fields[1:]) if marker == "TEXT" else line
        for sentence in split_sentences(content):
            yield MaterialUnit(unit_id, MaterialKind.TEXT, sentence)
            unit_id += 1


def prepare_archive(
    source: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> int:
    """Bereitet eine Textquelle bei konstant begrenztem Arbeitsspeicher vor."""

    source_path = Path(source)
    destination_path = Path(destination)
    if destination_path.exists() and not overwrite:
        raise FileExistsError(
            "Das NVBA-Archiv existiert bereits; --force wuerde seine Identitaet ersetzen"
        )
    with source_path.open("r", encoding="utf-8") as handle:
        return write_archive(source_units(handle), destination_path)


def write_archive(units: Iterable[MaterialUnit], destination: str | Path) -> int:
    path = Path(destination)
    if path.suffix.lower() != ".nvba":
        raise ValueError("Ein Trainingsarchiv muss die Endung .nvba besitzen")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fingerprint = 0xCBF29CE484222325
    with path.open("w+b") as output, tempfile.TemporaryFile() as index_file:
        output.write(HEADER.pack(MAGIC, VERSION_MAJOR, VERSION_MINOR, 0, 0, 0))
        for unit in units:
            payload = _encode_unit(unit)
            offset = output.tell()
            output.write(payload)
            low, high = concept_signature(
                f"{unit.text} {unit.expected} {unit.context}"
            )
            checksum = zlib.crc32(payload) & 0xFFFFFFFF
            packed = INDEX.pack(
                offset,
                len(payload),
                int(unit.kind),
                low,
                high,
                unit.unit_id,
                checksum,
            )
            index_file.write(packed)
            fingerprint = _fnv1a64(packed, fingerprint)
            fingerprint = _fnv1a64(payload, fingerprint)
            count += 1
        index_offset = output.tell()
        index_file.seek(0)
        while True:
            chunk = index_file.read(64 * 1024)
            if not chunk:
                break
            output.write(chunk)
        output.seek(0)
        output.write(
            HEADER.pack(
                MAGIC,
                VERSION_MAJOR,
                VERSION_MINOR,
                count,
                index_offset,
                fingerprint,
            )
        )
    return count


def append_material(
    archive_path: str | Path,
    kind: MaterialKind,
    text: str,
    expected: str = "",
    context: str = "",
) -> MaterialUnit:
    """Fuegt atomar eine Erfahrung hinzu und bewahrt die Archividentitaet."""

    archive = MaterialArchive(archive_path)
    if not text.strip():
        raise ValueError("Eine neue Erfahrung benoetigt Text")
    if kind == MaterialKind.TASK and not expected.strip():
        raise ValueError("Eine Auftragserfahrung benoetigt ein Ergebnis")
    highest_id = -1
    with archive.path.open("rb") as source:
        for position in range(archive.count):
            highest_id = max(highest_id, archive._read_index(source, position).unit_id)
    unit = MaterialUnit(
        highest_id + 1,
        kind,
        text.strip(),
        expected.strip(),
        context.strip(),
    )
    payload = _encode_unit(unit)
    low, high = concept_signature(f"{unit.text} {unit.expected} {unit.context}")
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    temporary = archive.path.with_suffix(".nvba.tmp")
    try:
        with archive.path.open("rb") as source, temporary.open("w+b") as output:
            output.write(
                HEADER.pack(
                    MAGIC,
                    VERSION_MAJOR,
                    VERSION_MINOR,
                    archive.count + 1,
                    0,
                    archive.fingerprint,
                )
            )
            source.seek(HEADER.size)
            remaining = archive.index_offset - HEADER.size
            while remaining:
                chunk = source.read(min(64 * 1024, remaining))
                if not chunk:
                    raise MaterialFormatError("Archiv endet vor seinem Index")
                output.write(chunk)
                remaining -= len(chunk)
            new_offset = output.tell()
            output.write(payload)
            new_index_offset = output.tell()
            source.seek(archive.index_offset)
            while True:
                chunk = source.read(64 * 1024)
                if not chunk:
                    break
                output.write(chunk)
            output.write(
                INDEX.pack(
                    new_offset,
                    len(payload),
                    int(kind),
                    low,
                    high,
                    unit.unit_id,
                    checksum,
                )
            )
            output.seek(0)
            output.write(
                HEADER.pack(
                    MAGIC,
                    VERSION_MAJOR,
                    VERSION_MINOR,
                    archive.count + 1,
                    new_index_offset,
                    archive.fingerprint,
                )
            )
        temporary.replace(archive.path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return unit


class MaterialArchive:
    """Wahlfreier, RAM-sparsamer Leser fuer vorbereitete Materialkapseln."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.suffix.lower() != ".nvba":
            raise ValueError("Ein Trainingsarchiv muss die Endung .nvba besitzen")
        with self.path.open("rb") as handle:
            raw = handle.read(HEADER.size)
            if len(raw) != HEADER.size:
                raise MaterialFormatError("Unvollstaendiger NVBA-Kopf")
            magic, major, minor, count, index_offset, fingerprint = HEADER.unpack(raw)
            size = handle.seek(0, 2)
        if magic != MAGIC:
            raise MaterialFormatError("Unbekannte NVBA-Kennung")
        if major != VERSION_MAJOR or minor > VERSION_MINOR:
            raise MaterialFormatError("Nicht unterstuetzte NVBA-Version")
        if index_offset < HEADER.size or index_offset + count * INDEX.size != size:
            raise MaterialFormatError("Ungueltige NVBA-Indexgrenzen")
        self.count = count
        self.index_offset = index_offset
        self.fingerprint = fingerprint

    def read(self, position: int) -> MaterialUnit:
        if position < 0 or position >= self.count:
            raise IndexError("Materialposition ausserhalb des Archivs")
        with self.path.open("rb") as handle:
            entry = self._read_index(handle, position)
            return self._read_payload(handle, entry)

    def read_unit_id(self, unit_id: int) -> MaterialUnit:
        """Liest eine Kapsel ueber ihre stabile Kennung ohne Gesamtindex im RAM."""

        with self.path.open("rb") as handle:
            for position in range(self.count):
                entry = self._read_index(handle, position)
                if entry.unit_id == unit_id:
                    return self._read_payload(handle, entry)
        raise KeyError(f"Unbekannte Materialkennung: {unit_id}")

    def iter_units(self, start: int = 0, limit: int | None = None) -> Iterator[MaterialUnit]:
        if start < 0 or start > self.count:
            raise IndexError("Materialstart ausserhalb des Archivs")
        amount = self.count - start if limit is None else max(0, min(limit, self.count - start))
        with self.path.open("rb") as handle:
            for position in range(start, start + amount):
                yield self._read_payload(handle, self._read_index(handle, position))

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 4,
        kind: MaterialKind | None = None,
        allowed_unit_ids: set[int] | frozenset[int] | None = None,
        scan_start: int = 0,
        scan_limit: int | None = None,
    ) -> tuple[MaterialMatch, ...]:
        """Durchsucht Indexspuren und laedt nur die besten ``limit`` Kapseln."""

        if limit <= 0 or self.count == 0:
            return ()
        if scan_start < 0 or scan_start >= self.count:
            raise IndexError("Suchstart ausserhalb des Archivs")
        amount = self.count - scan_start
        if scan_limit is not None:
            amount = min(amount, max(0, scan_limit))
        query_signature = concept_signature(query)
        best: list[tuple[float, int, _IndexEntry]] = []
        with self.path.open("rb") as handle:
            for position in range(scan_start, scan_start + amount):
                entry = self._read_index(handle, position)
                if kind is not None and entry.kind != kind:
                    continue
                if allowed_unit_ids is not None and entry.unit_id not in allowed_unit_ids:
                    continue
                score = signature_similarity(
                    query_signature, (entry.signature_low, entry.signature_high)
                )
                candidate = (score, -position, entry)
                if len(best) < limit:
                    heapq.heappush(best, candidate)
                elif candidate[:2] > best[0][:2]:
                    heapq.heapreplace(best, candidate)
            ordered = sorted(best, key=lambda item: (-item[0], -item[1]))
            return tuple(
                MaterialMatch(score, self._read_payload(handle, entry))
                for score, _, entry in ordered
            )

    def _read_index(self, handle: BinaryIO, position: int) -> _IndexEntry:
        handle.seek(self.index_offset + position * INDEX.size)
        raw = handle.read(INDEX.size)
        if len(raw) != INDEX.size:
            raise MaterialFormatError("Abgeschnittener NVBA-Index")
        offset, length, kind, low, high, unit_id, checksum = INDEX.unpack(raw)
        try:
            material_kind = MaterialKind(kind)
        except ValueError as error:
            raise MaterialFormatError("Unbekannte Materialart") from error
        if offset < HEADER.size or length < LENGTHS.size or offset + length > self.index_offset:
            raise MaterialFormatError("Ungueltiger Materialverweis")
        return _IndexEntry(offset, length, material_kind, low, high, unit_id, checksum)

    @staticmethod
    def _read_payload(handle: BinaryIO, entry: _IndexEntry) -> MaterialUnit:
        handle.seek(entry.offset)
        payload = handle.read(entry.length)
        if len(payload) != entry.length:
            raise MaterialFormatError("Abgeschnittene Materialkapsel")
        if zlib.crc32(payload) & 0xFFFFFFFF != entry.checksum:
            raise MaterialFormatError("Pruefsumme einer Materialkapsel stimmt nicht")
        text, expected, context = _decode_unit(payload)
        return MaterialUnit(entry.unit_id, entry.kind, text, expected, context)


def _encode_unit(unit: MaterialUnit) -> bytes:
    fields = tuple(value.encode("utf-8") for value in (unit.text, unit.expected, unit.context))
    if any(len(value) > MAX_FIELD_BYTES for value in fields):
        raise ValueError("Eine Materialkapsel ist zu gross")
    return LENGTHS.pack(*(len(value) for value in fields)) + b"".join(fields)


def _decode_unit(payload: bytes) -> tuple[str, str, str]:
    if len(payload) < LENGTHS.size:
        raise MaterialFormatError("Ungueltige Materialkapsel")
    lengths = LENGTHS.unpack_from(payload)
    if any(length > MAX_FIELD_BYTES for length in lengths) or LENGTHS.size + sum(lengths) != len(payload):
        raise MaterialFormatError("Ungueltige Feldlaengen in Materialkapsel")
    fields: list[str] = []
    cursor = LENGTHS.size
    try:
        for length in lengths:
            fields.append(payload[cursor : cursor + length].decode("utf-8"))
            cursor += length
    except UnicodeDecodeError as error:
        raise MaterialFormatError("Materialkapsel enthaelt ungueltiges UTF-8") from error
    return fields[0], fields[1], fields[2]
