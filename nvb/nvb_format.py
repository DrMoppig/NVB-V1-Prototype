"""Binäres NVB-Speicherformat.

Das Format ist kein JSON-, Pickle- oder Datenbank-Wrapper. Es ist ein eigener,
versionsgebundener Container aus typisierten NVB-Blöcken. Alle Zahlen werden
Little-Endian gespeichert. Ein CRC32 über den gesamten Nutzbereich erkennt
Beschädigungen, bevor Zustände konstruiert werden.
"""

from __future__ import annotations

import heapq
import struct
import tempfile
import zlib
from pathlib import Path
from typing import BinaryIO
from typing import TYPE_CHECKING

from .model import Connection, Dynamics, MemoryFrame, NeuronState, VirtualNeuron

if TYPE_CHECKING:
    from .brain import BrainConfig, NVBBrain


MAGIC = b"NVBRAIN\x1a"
FORMAT_MAJOR = 1
FORMAT_MINOR = 2
HEADER = struct.Struct("<8sHHQI")
SECTION_HEADER = struct.Struct("<4sQ")
MAX_FILE_SIZE = 512 * 1024 * 1024
MAX_COLLECTION_ITEMS = 10_000_000

REQUIRED_SECTIONS = {b"META", b"CONF", b"NEUR", b"CONN", b"EVNT", b"GROW", b"RAND"}

DYNAMICS_FIELDS = (
    "leak",
    "gain",
    "bias",
    "curvature",
    "memory_coupling",
    "adaptation_coupling",
    "trace_decay",
    "prediction_rate",
    "parameter_rate",
    "target_activity",
    "energy_recovery",
    "response_cost",
    "refractory_decay",
    "fire_threshold",
)

STATE_FLOAT_FIELDS = (
    "potential",
    "activation",
    "output",
    "prediction",
    "surprise",
    "trace",
    "adaptation",
    "energy",
    "refractory",
    "plastic_pressure",
)


class NVBFormatError(ValueError):
    """Die Datei ist beschädigt, unvollständig oder inkompatibel."""


class _Writer:
    def __init__(self) -> None:
        self.data = bytearray()

    def raw(self, value: bytes) -> None:
        self.data.extend(value)

    def u8(self, value: int) -> None:
        self.raw(struct.pack("<B", value))

    def u32(self, value: int) -> None:
        self.raw(struct.pack("<I", value))

    def u64(self, value: int) -> None:
        self.raw(struct.pack("<Q", value))

    def i64(self, value: int) -> None:
        self.raw(struct.pack("<q", value))

    def f64(self, value: float) -> None:
        self.raw(struct.pack("<d", value))

    def boolean(self, value: bool) -> None:
        self.u8(1 if value else 0)

    def text(self, value: str) -> None:
        encoded = value.encode("utf-8")
        self.u32(len(encoded))
        self.raw(encoded)

    def finish(self) -> bytes:
        return bytes(self.data)


class _FileWriter:
    """Schreibt Zahlen direkt in eine Datei statt in einen Gesamtpuffer."""

    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle

    def raw(self, value: bytes) -> None:
        self.handle.write(value)

    def u8(self, value: int) -> None:
        self.raw(struct.pack("<B", value))

    def u32(self, value: int) -> None:
        self.raw(struct.pack("<I", value))

    def u64(self, value: int) -> None:
        self.raw(struct.pack("<Q", value))

    def f64(self, value: float) -> None:
        self.raw(struct.pack("<d", value))

    def boolean(self, value: bool) -> None:
        self.u8(1 if value else 0)

    def text(self, value: str) -> None:
        encoded = value.encode("utf-8")
        self.u32(len(encoded))
        self.raw(encoded)


class _Reader:
    def __init__(self, data: bytes, context: str) -> None:
        self.data = memoryview(data)
        self.position = 0
        self.context = context

    def raw(self, size: int) -> bytes:
        if size < 0 or self.position + size > len(self.data):
            raise NVBFormatError(f"Unerwartetes Ende im Block {self.context}")
        result = self.data[self.position : self.position + size].tobytes()
        self.position += size
        return result

    def _number(self, pattern: str, size: int) -> int | float:
        return struct.unpack(pattern, self.raw(size))[0]

    def u8(self) -> int:
        return int(self._number("<B", 1))

    def u32(self) -> int:
        return int(self._number("<I", 4))

    def u64(self) -> int:
        return int(self._number("<Q", 8))

    def i64(self) -> int:
        return int(self._number("<q", 8))

    def f64(self) -> float:
        return float(self._number("<d", 8))

    def boolean(self) -> bool:
        value = self.u8()
        if value not in (0, 1):
            raise NVBFormatError(f"Ungültiger Wahrheitswert im Block {self.context}")
        return bool(value)

    def count(self) -> int:
        value = self.u32()
        if value > MAX_COLLECTION_ITEMS:
            raise NVBFormatError(f"Unzulässige Elementzahl im Block {self.context}")
        return value

    def text(self) -> str:
        size = self.u32()
        try:
            return self.raw(size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise NVBFormatError(f"Ungültiger Text im Block {self.context}") from error

    def ensure_finished(self) -> None:
        if self.position != len(self.data):
            raise NVBFormatError(f"Überzählige Daten im Block {self.context}")


class _StreamReader:
    """Begrenzt einen Dateistrom auf genau einen NVB-Block."""

    def __init__(self, handle: BinaryIO, length: int, context: str) -> None:
        self.handle = handle
        self.length = length
        self.position = 0
        self.context = context

    def raw(self, size: int) -> bytes:
        if size < 0 or self.position + size > self.length:
            raise NVBFormatError(f"Unerwartetes Ende im Block {self.context}")
        result = self.handle.read(size)
        if len(result) != size:
            raise NVBFormatError(f"Unerwartetes Dateiende im Block {self.context}")
        self.position += size
        return result

    def _number(self, pattern: str, size: int) -> int | float:
        return struct.unpack(pattern, self.raw(size))[0]

    def u8(self) -> int:
        return int(self._number("<B", 1))

    def u32(self) -> int:
        return int(self._number("<I", 4))

    def u64(self) -> int:
        return int(self._number("<Q", 8))

    def i64(self) -> int:
        return int(self._number("<q", 8))

    def f64(self) -> float:
        return float(self._number("<d", 8))

    def boolean(self) -> bool:
        value = self.u8()
        if value not in (0, 1):
            raise NVBFormatError(f"Ungültiger Wahrheitswert im Block {self.context}")
        return bool(value)

    def count(self) -> int:
        value = self.u32()
        if value > MAX_COLLECTION_ITEMS:
            raise NVBFormatError(f"Unzulässige Elementzahl im Block {self.context}")
        return value

    def text(self) -> str:
        size = self.u32()
        try:
            return self.raw(size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise NVBFormatError(f"Ungültiger Text im Block {self.context}") from error

    def ensure_finished(self) -> None:
        if self.position != self.length:
            raise NVBFormatError(f"Überzählige Daten im Block {self.context}")


def encode_virtual_neuron(neuron: VirtualNeuron) -> bytes:
    """Kodiert genau einen autonomen Neuronenzustand fuer NVB-Seiten."""

    writer = _Writer()
    writer.text(neuron.neuron_id)
    for name in DYNAMICS_FIELDS:
        writer.f64(getattr(neuron.dynamics, name))
    for name in STATE_FLOAT_FIELDS:
        writer.f64(getattr(neuron.state, name))
    writer.u64(neuron.state.age)
    writer.u64(neuron.state.fires)
    writer.u32(neuron.memory_capacity)
    labels = sorted(neuron.labels)
    writer.u32(len(labels))
    for label in labels:
        writer.text(label)
    writer.u32(len(neuron.memory))
    for frame in neuron.memory:
        writer.u64(frame.tick)
        writer.f64(frame.received)
        writer.f64(frame.predicted)
        writer.f64(frame.surprise)
        writer.f64(frame.activation)
        writer.f64(frame.output)
        writer.f64(frame.energy)
    return writer.finish()


def decode_virtual_neuron(data: bytes) -> VirtualNeuron:
    """Rekonstruiert genau einen zuvor kodierten Neuronenzustand."""

    reader = _Reader(data, "PAGE-NEURON")
    neuron_id = reader.text()
    dynamics = Dynamics(**{name: reader.f64() for name in DYNAMICS_FIELDS})
    state_values = {name: reader.f64() for name in STATE_FLOAT_FIELDS}
    state_values["age"] = reader.u64()
    state_values["fires"] = reader.u64()
    state = NeuronState(**state_values)
    memory_capacity = reader.u32()
    labels = {reader.text() for _ in range(reader.count())}
    memory = [
        MemoryFrame(
            tick=reader.u64(),
            received=reader.f64(),
            predicted=reader.f64(),
            surprise=reader.f64(),
            activation=reader.f64(),
            output=reader.f64(),
            energy=reader.f64(),
        )
        for _ in range(reader.count())
    ]
    if len(memory) > memory_capacity:
        raise NVBFormatError("Ausgelagertes Neuron ueberschreitet Gedächtniskapazitaet")
    reader.ensure_finished()
    return VirtualNeuron(
        neuron_id=neuron_id,
        dynamics=dynamics,
        state=state,
        memory_capacity=memory_capacity,
        memory=memory,
        labels=labels,
    )


def encode_connection(connection: Connection) -> bytes:
    writer = _Writer()
    writer.text(connection.source)
    writer.text(connection.target)
    writer.f64(connection.weight)
    writer.u32(connection.delay)
    writer.f64(connection.learning_rate)
    writer.f64(connection.eligibility)
    writer.f64(connection.utility)
    writer.u64(connection.age)
    writer.u64(connection.quiet_ticks)
    writer.boolean(connection.frozen)
    return writer.finish()


def decode_connection(data: bytes) -> Connection:
    reader = _Reader(data, "PAGE-CONNECTION")
    connection = Connection(
        source=reader.text(),
        target=reader.text(),
        weight=reader.f64(),
        delay=reader.u32(),
        learning_rate=reader.f64(),
        eligibility=reader.f64(),
        utility=reader.f64(),
        age=reader.u64(),
        quiet_ticks=reader.u64(),
        frozen=reader.boolean(),
    )
    reader.ensure_finished()
    return connection


def encode_brain(brain: "NVBBrain") -> bytes:
    """Kodiert den vollständigen lebenden Zustand eines Brains."""

    sections = (
        (b"META", _encode_meta(brain)),
        (b"CONF", _encode_config(brain.config)),
        (b"NEUR", _encode_neurons(brain)),
        (b"EXPR", _encode_experience_states(brain)),
        (b"CONN", _encode_connections(brain)),
        (b"EVNT", _encode_events(brain)),
        (b"FOCS", _encode_focus_events(brain)),
        (b"GROW", _encode_growth(brain)),
        (b"RAND", _encode_random(brain)),
    )
    payload = bytearray()
    for tag, data in sections:
        payload.extend(SECTION_HEADER.pack(tag, len(data)))
        payload.extend(data)
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    return HEADER.pack(MAGIC, FORMAT_MAJOR, FORMAT_MINOR, len(payload), checksum) + payload


def encode_brain_file(brain: "NVBBrain", path: str | Path) -> None:
    """Speichert blockweise und atomar, ohne einen Gesamtpuffer im RAM."""

    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with tempfile.TemporaryFile() as payload:
        def byte_section(tag: bytes, data: bytes) -> None:
            payload.write(SECTION_HEADER.pack(tag, len(data)))
            payload.write(data)

        def stream_section(tag: bytes, operation) -> None:
            header_position = payload.tell()
            payload.write(SECTION_HEADER.pack(tag, 0))
            start = payload.tell()
            operation(_FileWriter(payload))
            end = payload.tell()
            payload.seek(header_position)
            payload.write(SECTION_HEADER.pack(tag, end - start))
            payload.seek(end)

        byte_section(b"META", _encode_meta(brain))
        byte_section(b"CONF", _encode_config(brain.config))
        stream_section(b"NEUR", lambda writer: _write_neurons(writer, brain))
        stream_section(
            b"EXPR", lambda writer: _write_experience_states(writer, brain)
        )
        stream_section(b"CONN", lambda writer: _write_connections(writer, brain))
        stream_section(b"EVNT", lambda writer: _write_events(writer, brain))
        byte_section(b"FOCS", _encode_focus_events(brain))
        stream_section(b"GROW", lambda writer: _write_growth(writer, brain))
        byte_section(b"RAND", _encode_random(brain))

        payload_size = payload.tell()
        payload.seek(0)
        checksum = 0
        while True:
            chunk = payload.read(1024 * 1024)
            if not chunk:
                break
            checksum = zlib.crc32(chunk, checksum)
        payload.seek(0)
        with temporary.open("wb") as output:
            output.write(
                HEADER.pack(
                    MAGIC,
                    FORMAT_MAJOR,
                    FORMAT_MINOR,
                    payload_size,
                    checksum & 0xFFFFFFFF,
                )
            )
            while True:
                chunk = payload.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    temporary.replace(destination)


def decode_brain(data: bytes) -> "NVBBrain":
    """Validiert eine NVB-Datei und rekonstruiert ihr Brain."""

    from .brain import BrainConfig, NVBBrain

    if len(data) > MAX_FILE_SIZE:
        raise NVBFormatError("NVB-Datei überschreitet die Sicherheitsgrenze")
    if len(data) < HEADER.size:
        raise NVBFormatError("Datei ist zu kurz für einen NVB-Kopf")
    magic, major, minor, payload_size, expected_crc = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise NVBFormatError("Keine NVB-Datei: Dateikennung fehlt")
    if major != FORMAT_MAJOR:
        raise NVBFormatError(
            f"NVB-Hauptversion {major} wird nicht unterstützt (erwartet {FORMAT_MAJOR})"
        )
    if minor > FORMAT_MINOR:
        raise NVBFormatError(
            f"NVB-Unterversion {minor} ist neuer als diese Laufzeit"
        )
    payload = data[HEADER.size :]
    if payload_size != len(payload):
        raise NVBFormatError("Gespeicherte Dateilänge stimmt nicht")
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise NVBFormatError("NVB-Prüfsumme stimmt nicht; Datei ist beschädigt")

    sections = _split_sections(payload)
    missing = REQUIRED_SECTIONS - sections.keys()
    if missing:
        names = ", ".join(tag.decode("ascii") for tag in sorted(missing))
        raise NVBFormatError(f"Erforderliche NVB-Blöcke fehlen: {names}")

    config = _decode_config(sections[b"CONF"], BrainConfig)
    brain = NVBBrain(config)
    _decode_meta(sections[b"META"], brain)
    _decode_neurons(sections[b"NEUR"], brain)
    if b"EXPR" in sections:
        _decode_experience_states(sections[b"EXPR"], brain)
    _decode_connections(sections[b"CONN"], brain)
    _decode_events(sections[b"EVNT"], brain)
    if b"FOCS" in sections:
        _decode_focus_events(sections[b"FOCS"], brain)
    _decode_growth(sections[b"GROW"], brain)
    _decode_random(sections[b"RAND"], brain)
    return brain


def decode_brain_file(path: str | Path) -> "NVBBrain":
    """Laedt einen Zustand blockweise, ohne die gesamte Datei zu duplizieren."""

    from .brain import BrainConfig, NVBBrain

    source = Path(path)
    size = source.stat().st_size
    if size > MAX_FILE_SIZE:
        raise NVBFormatError("NVB-Datei überschreitet die Sicherheitsgrenze")
    with source.open("rb") as handle:
        raw_header = handle.read(HEADER.size)
        if len(raw_header) != HEADER.size:
            raise NVBFormatError("Datei ist zu kurz für einen NVB-Kopf")
        magic, major, minor, payload_size, expected_crc = HEADER.unpack(raw_header)
        if magic != MAGIC:
            raise NVBFormatError("Keine NVB-Datei: Dateikennung fehlt")
        if major != FORMAT_MAJOR:
            raise NVBFormatError(
                f"NVB-Hauptversion {major} wird nicht unterstützt (erwartet {FORMAT_MAJOR})"
            )
        if minor > FORMAT_MINOR:
            raise NVBFormatError(
                f"NVB-Unterversion {minor} ist neuer als diese Laufzeit"
            )
        if HEADER.size + payload_size != size:
            raise NVBFormatError("Gespeicherte Dateilänge stimmt nicht")

        checksum = 0
        remaining = payload_size
        while remaining:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise NVBFormatError("NVB-Datei endet innerhalb der Nutzdaten")
            checksum = zlib.crc32(chunk, checksum)
            remaining -= len(chunk)
        if checksum & 0xFFFFFFFF != expected_crc:
            raise NVBFormatError("NVB-Prüfsumme stimmt nicht; Datei ist beschädigt")

        sections: dict[bytes, tuple[int, int]] = {}
        cursor = HEADER.size
        while cursor < size:
            handle.seek(cursor)
            raw = handle.read(SECTION_HEADER.size)
            if len(raw) != SECTION_HEADER.size:
                raise NVBFormatError("Abgeschnittener NVB-Blockkopf")
            tag, length = SECTION_HEADER.unpack(raw)
            data_offset = cursor + SECTION_HEADER.size
            if data_offset + length > size:
                raise NVBFormatError("NVB-Block liegt ausserhalb der Datei")
            if tag in sections:
                raise NVBFormatError(f"NVB-Block {tag!r} ist doppelt vorhanden")
            sections[tag] = (data_offset, length)
            cursor = data_offset + length
        if cursor != size:
            raise NVBFormatError("Ungueltige NVB-Blockgrenze")
        missing = REQUIRED_SECTIONS - sections.keys()
        if missing:
            names = ", ".join(tag.decode("ascii") for tag in sorted(missing))
            raise NVBFormatError(f"Erforderliche NVB-Blöcke fehlen: {names}")

        def section_bytes(tag: bytes) -> bytes:
            offset, length = sections[tag]
            handle.seek(offset)
            data = handle.read(length)
            if len(data) != length:
                raise NVBFormatError(f"NVB-Block {tag!r} ist abgeschnitten")
            return data

        def section_reader(tag: bytes) -> _StreamReader:
            offset, length = sections[tag]
            handle.seek(offset)
            return _StreamReader(handle, length, tag.decode("ascii"))

        config = _decode_config(section_bytes(b"CONF"), BrainConfig)
        brain = NVBBrain(config)
        _decode_meta(section_bytes(b"META"), brain)
        _decode_neurons_reader(section_reader(b"NEUR"), brain)
        if b"EXPR" in sections:
            _decode_experience_states_reader(section_reader(b"EXPR"), brain)
        _decode_connections_reader(section_reader(b"CONN"), brain)
        _decode_events_reader(section_reader(b"EVNT"), brain)
        if b"FOCS" in sections:
            _decode_focus_events(section_bytes(b"FOCS"), brain)
        _decode_growth_reader(section_reader(b"GROW"), brain)
        _decode_random(section_bytes(b"RAND"), brain)
        return brain


def inspect_brain_counts(path: str | Path) -> tuple[int, int]:
    """Validiert eine NVB-Datei und liest nur Neuronen-/Verbindungszahlen."""

    source = Path(path)
    size = source.stat().st_size
    if size > MAX_FILE_SIZE:
        raise NVBFormatError("NVB-Datei überschreitet die Sicherheitsgrenze")
    with source.open("rb") as handle:
        raw_header = handle.read(HEADER.size)
        if len(raw_header) != HEADER.size:
            raise NVBFormatError("Datei ist zu kurz für einen NVB-Kopf")
        magic, major, minor, payload_size, expected_crc = HEADER.unpack(raw_header)
        if magic != MAGIC:
            raise NVBFormatError("Keine NVB-Datei: Dateikennung fehlt")
        if major != FORMAT_MAJOR or minor > FORMAT_MINOR:
            raise NVBFormatError("NVB-Formatversion wird nicht unterstützt")
        if HEADER.size + payload_size != size:
            raise NVBFormatError("Gespeicherte Dateilänge stimmt nicht")

        checksum = 0
        remaining = payload_size
        while remaining:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise NVBFormatError("NVB-Datei endet innerhalb der Nutzdaten")
            checksum = zlib.crc32(chunk, checksum)
            remaining -= len(chunk)
        if checksum & 0xFFFFFFFF != expected_crc:
            raise NVBFormatError("NVB-Prüfsumme stimmt nicht; Datei ist beschädigt")

        sections: dict[bytes, tuple[int, int]] = {}
        cursor = HEADER.size
        while cursor < size:
            handle.seek(cursor)
            raw = handle.read(SECTION_HEADER.size)
            if len(raw) != SECTION_HEADER.size:
                raise NVBFormatError("Abgeschnittener NVB-Blockkopf")
            tag, length = SECTION_HEADER.unpack(raw)
            data_offset = cursor + SECTION_HEADER.size
            if data_offset + length > size:
                raise NVBFormatError("NVB-Block liegt ausserhalb der Datei")
            sections[tag] = (data_offset, length)
            cursor = data_offset + length
        missing = {b"NEUR", b"CONN"} - sections.keys()
        if missing:
            raise NVBFormatError("NVB-Zählblöcke fehlen")

        def collection_count(tag: bytes) -> int:
            offset, length = sections[tag]
            if length < 4:
                raise NVBFormatError(f"NVB-Block {tag!r} enthält keine Anzahl")
            handle.seek(offset)
            raw = handle.read(4)
            count = struct.unpack("<I", raw)[0]
            if count > MAX_COLLECTION_ITEMS:
                raise NVBFormatError(f"Unzulässige Elementzahl in {tag!r}")
            return count

        return collection_count(b"NEUR"), collection_count(b"CONN")


def _split_sections(payload: bytes) -> dict[bytes, bytes]:
    reader = _Reader(payload, "CONTAINER")
    sections: dict[bytes, bytes] = {}
    while reader.position < len(reader.data):
        tag = reader.raw(4)
        length = reader.u64()
        if tag in sections:
            raise NVBFormatError(f"NVB-Block {tag!r} ist doppelt vorhanden")
        sections[tag] = reader.raw(length)
    reader.ensure_finished()
    return sections


def _encode_meta(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    writer.u64(brain.tick)
    writer.u64(brain._event_sequence)
    writer.u64(brain._birth_sequence)
    writer.i64(brain._last_birth_tick)
    return writer.finish()


def _decode_meta(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "META")
    brain.tick = reader.u64()
    brain._event_sequence = reader.u64()
    brain._birth_sequence = reader.u64()
    brain._last_birth_tick = reader.i64()
    reader.ensure_finished()


def _encode_config(config: "BrainConfig") -> bytes:
    writer = _Writer()
    writer.i64(config.seed)
    writer.u32(config.structural_interval)
    writer.f64(config.growth_threshold)
    writer.f64(config.growth_score_decay)
    writer.u32(config.max_connections_per_neuron)
    writer.u64(config.prune_min_age)
    writer.f64(config.prune_utility)
    writer.f64(config.neurogenesis_threshold)
    writer.u64(config.neurogenesis_cooldown)
    writer.u32(config.max_neurons)
    writer.boolean(config.enable_neurogenesis)
    return writer.finish()


def _decode_config(data: bytes, config_type: type["BrainConfig"]) -> "BrainConfig":
    reader = _Reader(data, "CONF")
    config = config_type(
        seed=reader.i64(),
        structural_interval=reader.u32(),
        growth_threshold=reader.f64(),
        growth_score_decay=reader.f64(),
        max_connections_per_neuron=reader.u32(),
        prune_min_age=reader.u64(),
        prune_utility=reader.f64(),
        neurogenesis_threshold=reader.f64(),
        neurogenesis_cooldown=reader.u64(),
        max_neurons=reader.u32(),
        enable_neurogenesis=reader.boolean(),
    )
    reader.ensure_finished()
    return config


def _encode_neurons(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    _write_neurons(writer, brain)
    return writer.finish()


def _write_neurons(writer: _Writer | _FileWriter, brain: "NVBBrain") -> None:
    writer.u32(len(brain.neurons))
    for neuron in brain.neurons.values():
        writer.text(neuron.neuron_id)
        for name in DYNAMICS_FIELDS:
            writer.f64(getattr(neuron.dynamics, name))
        for name in STATE_FLOAT_FIELDS:
            writer.f64(getattr(neuron.state, name))
        writer.u64(neuron.state.age)
        writer.u64(neuron.state.fires)
        writer.u32(neuron.memory_capacity)
        labels = sorted(neuron.labels)
        writer.u32(len(labels))
        for label in labels:
            writer.text(label)
        writer.u32(len(neuron.memory))
        for frame in neuron.memory:
            writer.u64(frame.tick)
            writer.f64(frame.received)
            writer.f64(frame.predicted)
            writer.f64(frame.surprise)
            writer.f64(frame.activation)
            writer.f64(frame.output)
            writer.f64(frame.energy)


def _decode_neurons(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "NEUR")
    _decode_neurons_reader(reader, brain)


def _decode_neurons_reader(reader: _Reader | _StreamReader, brain: "NVBBrain") -> None:
    for _ in range(reader.count()):
        neuron_id = reader.text()
        if neuron_id in brain.neurons:
            raise NVBFormatError(f"Neuron {neuron_id!r} ist doppelt gespeichert")
        dynamics = Dynamics(**{name: reader.f64() for name in DYNAMICS_FIELDS})
        state_values = {name: reader.f64() for name in STATE_FLOAT_FIELDS}
        state_values["age"] = reader.u64()
        state_values["fires"] = reader.u64()
        state = NeuronState(**state_values)
        memory_capacity = reader.u32()
        labels = {reader.text() for _ in range(reader.count())}
        memory = []
        for _ in range(reader.count()):
            memory.append(
                MemoryFrame(
                    tick=reader.u64(),
                    received=reader.f64(),
                    predicted=reader.f64(),
                    surprise=reader.f64(),
                    activation=reader.f64(),
                    output=reader.f64(),
                    energy=reader.f64(),
                )
            )
        if len(memory) > memory_capacity:
            raise NVBFormatError(f"Gedächtnis von {neuron_id!r} überschreitet Kapazität")
        brain.neurons[neuron_id] = VirtualNeuron(
            neuron_id=neuron_id,
            dynamics=dynamics,
            state=state,
            memory_capacity=memory_capacity,
            memory=memory,
            labels=labels,
        )
    reader.ensure_finished()


def _encode_experience_states(brain: "NVBBrain") -> bytes:
    """Kodiert die handlungsbezogene Langzeitspur getrennt vom Tickzustand.

    Der optionale Block haelt Dateien der Version 1.0/1.1 lesbar. Alte
    Neuronen beginnen nach dem Laden einfach mit einer leeren Erfahrungsspur.
    """

    writer = _Writer()
    _write_experience_states(writer, brain)
    return writer.finish()


def _write_experience_states(
    writer: _Writer | _FileWriter, brain: "NVBBrain"
) -> None:
    experienced = [
        neuron
        for neuron in brain.neurons.values()
        if neuron.state.experience_count
        or neuron.state.outcome_mean
        or neuron.state.outcome_m2
        or neuron.state.experience_confidence
        or neuron.state.last_outcome
    ]
    writer.u32(len(experienced))
    for neuron in experienced:
        state = neuron.state
        writer.text(neuron.neuron_id)
        writer.u64(state.experience_count)
        writer.f64(state.outcome_mean)
        writer.f64(state.outcome_m2)
        writer.f64(state.experience_confidence)
        writer.f64(state.last_outcome)


def _decode_experience_states(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "EXPR")
    _decode_experience_states_reader(reader, brain)


def _decode_experience_states_reader(
    reader: _Reader | _StreamReader, brain: "NVBBrain"
) -> None:
    seen: set[str] = set()
    for _ in range(reader.count()):
        neuron_id = reader.text()
        if neuron_id in seen:
            raise NVBFormatError("Erfahrungsspur ist doppelt gespeichert")
        seen.add(neuron_id)
        neuron = brain.neurons.get(neuron_id)
        if neuron is None:
            raise NVBFormatError("Erfahrungsspur verweist auf ein fehlendes Neuron")
        state = neuron.state
        state.experience_count = reader.u64()
        state.outcome_mean = reader.f64()
        state.outcome_m2 = reader.f64()
        state.experience_confidence = reader.f64()
        state.last_outcome = reader.f64()
    reader.ensure_finished()


def _encode_connections(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    _write_connections(writer, brain)
    return writer.finish()


def _write_connections(writer: _Writer | _FileWriter, brain: "NVBBrain") -> None:
    writer.u32(len(brain.connections))
    for connection in brain.connections.values():
        writer.text(connection.source)
        writer.text(connection.target)
        writer.f64(connection.weight)
        writer.u32(connection.delay)
        writer.f64(connection.learning_rate)
        writer.f64(connection.eligibility)
        writer.f64(connection.utility)
        writer.u64(connection.age)
        writer.u64(connection.quiet_ticks)
        writer.boolean(connection.frozen)


def _decode_connections(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "CONN")
    _decode_connections_reader(reader, brain)


def _decode_connections_reader(
    reader: _Reader | _StreamReader, brain: "NVBBrain"
) -> None:
    for _ in range(reader.count()):
        connection = Connection(
            source=reader.text(),
            target=reader.text(),
            weight=reader.f64(),
            delay=reader.u32(),
            learning_rate=reader.f64(),
            eligibility=reader.f64(),
            utility=reader.f64(),
            age=reader.u64(),
            quiet_ticks=reader.u64(),
            frozen=reader.boolean(),
        )
        if connection.source not in brain.neurons or connection.target not in brain.neurons:
            raise NVBFormatError("Verbindung verweist auf ein fehlendes Neuron")
        if connection.key in brain.connections:
            raise NVBFormatError("Verbindung ist doppelt gespeichert")
        brain.connections[connection.key] = connection
    reader.ensure_finished()


def _encode_events(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    _write_events(writer, brain)
    return writer.finish()


def _write_events(writer: _Writer | _FileWriter, brain: "NVBBrain") -> None:
    writer.u32(len(brain._events))
    for delivery_tick, sequence, source, target, value in brain._events:
        writer.u64(delivery_tick)
        writer.u64(sequence)
        writer.text(source)
        writer.text(target)
        writer.f64(value)


def _decode_events(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "EVNT")
    _decode_events_reader(reader, brain)


def _decode_events_reader(reader: _Reader | _StreamReader, brain: "NVBBrain") -> None:
    brain._events = []
    for _ in range(reader.count()):
        event = (
            reader.u64(),
            reader.u64(),
            reader.text(),
            reader.text(),
            reader.f64(),
        )
        if event[2] not in brain.neurons or event[3] not in brain.neurons:
            raise NVBFormatError("Signalereignis verweist auf ein fehlendes Neuron")
        brain._events.append(event)
    heapq.heapify(brain._events)
    reader.ensure_finished()


def _encode_focus_events(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    sequences = sorted(brain._focused_event_sequences)
    writer.u32(len(sequences))
    for sequence in sequences:
        writer.u64(sequence)
    return writer.finish()


def _decode_focus_events(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "FOCS")
    valid_sequences = {event[1] for event in brain._events}
    focused = {reader.u64() for _ in range(reader.count())}
    if not focused <= valid_sequences:
        raise NVBFormatError("Fokuswelle verweist auf ein fehlendes Signal")
    brain._focused_event_sequences = focused
    reader.ensure_finished()


def _encode_growth(brain: "NVBBrain") -> bytes:
    writer = _Writer()
    _write_growth(writer, brain)
    return writer.finish()


def _write_growth(writer: _Writer | _FileWriter, brain: "NVBBrain") -> None:
    writer.u32(len(brain._growth_scores))
    for (source, target), score in brain._growth_scores.items():
        writer.text(source)
        writer.text(target)
        writer.f64(score)


def _decode_growth(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "GROW")
    _decode_growth_reader(reader, brain)


def _decode_growth_reader(reader: _Reader | _StreamReader, brain: "NVBBrain") -> None:
    brain._growth_scores = {}
    for _ in range(reader.count()):
        source = reader.text()
        target = reader.text()
        score = reader.f64()
        if source not in brain.neurons or target not in brain.neurons:
            raise NVBFormatError("Wachstumsspur verweist auf ein fehlendes Neuron")
        brain._growth_scores[(source, target)] = score
    reader.ensure_finished()


def _encode_random(brain: "NVBBrain") -> bytes:
    version, internal, gaussian = brain._rng.getstate()
    writer = _Writer()
    writer.u32(version)
    writer.u32(len(internal))
    for value in internal:
        writer.u32(value)
    writer.boolean(gaussian is not None)
    if gaussian is not None:
        writer.f64(gaussian)
    return writer.finish()


def _decode_random(data: bytes, brain: "NVBBrain") -> None:
    reader = _Reader(data, "RAND")
    version = reader.u32()
    internal = tuple(reader.u32() for _ in range(reader.count()))
    gaussian = reader.f64() if reader.boolean() else None
    reader.ensure_finished()
    try:
        brain._rng.setstate((version, internal, gaussian))
    except (TypeError, ValueError) as error:
        raise NVBFormatError("Ungültiger Zufallszustand") from error
