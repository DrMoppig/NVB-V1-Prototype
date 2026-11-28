"""Elementare Zustandsobjekte des NVB.

Es gibt absichtlich keine Matrix, keinen Layer und keine Backpropagation. Ein
Neuron ist ein eigenständiger Zustandsautomat mit lokalen Parametern und
begrenztem Aktivitätsgedächtnis.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def signed_rational(value: float, curvature: float) -> float:
    """Stetige, beschränkte Aktivierung ohne Exponentialfunktion.

    Die individuelle ``curvature`` verändert die Reaktionskurve jedes Neurons.
    """

    return value / (1.0 + curvature * abs(value))


@dataclass(slots=True)
class Dynamics:
    """Veränderliche, individuelle Rechenparameter eines Neurons."""

    leak: float = 0.72
    gain: float = 1.0
    bias: float = 0.0
    curvature: float = 1.0
    memory_coupling: float = 0.12
    adaptation_coupling: float = 0.18
    trace_decay: float = 0.86
    prediction_rate: float = 0.08
    parameter_rate: float = 0.002
    target_activity: float = 0.18
    energy_recovery: float = 0.045
    response_cost: float = 0.035
    refractory_decay: float = 0.68
    fire_threshold: float = 0.28


@dataclass(slots=True)
class NeuronState:
    potential: float = 0.0
    activation: float = 0.0
    output: float = 0.0
    prediction: float = 0.0
    surprise: float = 0.0
    trace: float = 0.0
    adaptation: float = 0.0
    energy: float = 1.0
    refractory: float = 0.0
    age: int = 0
    fires: int = 0
    plastic_pressure: float = 0.0
    # Eigene Langzeitspur fuer Handlungsfolgen. Diese Werte werden nicht von
    # jedem elektrischen Tick ueberschrieben. Ein Erfahrungsneuron kann damit
    # die Folgen seiner eigenen Aktivierung ueber viele Episoden verdichten.
    experience_count: int = 0
    outcome_mean: float = 0.0
    outcome_m2: float = 0.0
    experience_confidence: float = 0.0
    last_outcome: float = 0.0


@dataclass(slots=True)
class MemoryFrame:
    tick: int
    received: float
    predicted: float
    surprise: float
    activation: float
    output: float
    energy: float


@dataclass(slots=True)
class VirtualNeuron:
    """Ein autonomer lokaler Signalprozessor.

    ``integrate`` kennt weder den Gesamtgraphen noch ein globales Lernziel. Das
    Neuron passt Vorhersage, Homöostase und Verstärkung nur aus seiner eigenen
    Erfahrung an.
    """

    neuron_id: str
    dynamics: Dynamics = field(default_factory=Dynamics)
    state: NeuronState = field(default_factory=NeuronState)
    memory_capacity: int = 96
    memory: list[MemoryFrame] = field(default_factory=list)
    labels: set[str] = field(default_factory=set)

    def integrate(self, received: float, tick: int) -> MemoryFrame:
        d = self.dynamics
        s = self.state

        predicted_before = s.prediction
        surprise = received - predicted_before
        signed_adaptation = s.adaptation if s.potential >= 0.0 else -s.adaptation
        drive = (
            d.leak * s.potential
            + d.gain * (received + d.bias)
            + d.memory_coupling * s.trace
            - d.adaptation_coupling * signed_adaptation
        )
        activation = signed_rational(drive, d.curvature)

        energy = clamp(
            s.energy + d.energy_recovery * (1.0 - s.energy), 0.0, 1.0
        )
        refractory_gate = 1.0 - clamp(s.refractory, 0.0, 0.95)
        output = activation * energy * refractory_gate
        fired = abs(output) >= d.fire_threshold
        if fired:
            energy = clamp(energy - d.response_cost * abs(output), 0.0, 1.0)
            refractory = clamp(s.refractory + 0.22 * abs(output), 0.0, 0.95)
        else:
            refractory = s.refractory * d.refractory_decay

        # Lokale prädiktive Anpassung und Aktivitätshomöostase.
        prediction = predicted_before + d.prediction_rate * surprise
        trace = d.trace_decay * s.trace + (1.0 - d.trace_decay) * output
        adaptation = clamp(
            0.98 * s.adaptation
            + 0.02 * (abs(activation) - d.target_activity),
            -0.5,
            1.5,
        )
        activity_error = d.target_activity - abs(activation)
        d.gain = clamp(d.gain + d.parameter_rate * activity_error, 0.15, 3.5)
        d.bias = clamp(d.bias - d.parameter_rate * activation, -1.5, 1.5)

        s.potential = drive
        s.activation = activation
        s.output = output
        s.prediction = prediction
        s.surprise = surprise
        s.trace = trace
        s.adaptation = adaptation
        s.energy = energy
        s.refractory = refractory
        s.age += 1
        s.fires += int(fired)
        s.plastic_pressure = 0.97 * s.plastic_pressure + 0.03 * abs(surprise)

        frame = MemoryFrame(
            tick=tick,
            received=received,
            predicted=predicted_before,
            surprise=surprise,
            activation=activation,
            output=output,
            energy=energy,
        )
        self.memory.append(frame)
        if len(self.memory) > self.memory_capacity:
            del self.memory[: len(self.memory) - self.memory_capacity]
        return frame

@dataclass(slots=True)
class Connection:
    """Gerichtete, verzögerte und lokal plastische Verbindung."""

    source: str
    target: str
    weight: float
    delay: int = 1
    learning_rate: float = 0.012
    eligibility: float = 0.0
    utility: float = 0.0
    age: int = 0
    quiet_ticks: int = 0
    frozen: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)

    def adapt(self, source_trace: float, target_surprise: float) -> float:
        """Dreifaktor-artige lokale Regel: Spur × Überraschung × Lernrate."""

        # Eine eingefrorene Nullraten-Verbindung ist ein bewusst manuell
        # verdichteter Erfahrungskontakt. Ihre Nutzenspur wird vom beteiligten
        # Neuron aktualisiert und darf nicht durch elektrische Leerticks
        # ueberschrieben werden.
        if self.frozen and self.learning_rate == 0.0:
            return 0.0
        self.age += 1
        contribution = source_trace * target_surprise
        self.eligibility = 0.9 * self.eligibility + contribution
        self.utility = 0.985 * self.utility + 0.015 * abs(contribution)
        self.quiet_ticks = self.quiet_ticks + 1 if abs(contribution) < 0.002 else 0
        if self.frozen:
            return 0.0
        delta = self.learning_rate * self.eligibility - 0.0003 * self.weight
        old = self.weight
        self.weight = clamp(self.weight + delta, -3.0, 3.0)
        return self.weight - old
