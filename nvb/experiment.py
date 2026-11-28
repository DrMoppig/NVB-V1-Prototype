"""Reproduzierbare kleine Experimente für den NVB-Kern."""

from __future__ import annotations

import argparse

from .brain import BrainConfig, NVBBrain
from .model import Dynamics


def temporal_association(cycles: int = 160) -> dict[str, float | int]:
    """A gefolgt von B: misst Verbindungsänderung und gelernte Hinweisantwort."""

    config = BrainConfig(
        seed=11,
        structural_interval=0,
        enable_neurogenesis=False,
    )
    brain = NVBBrain(config)
    stable = Dynamics(
        leak=0.35,
        gain=1.0,
        bias=0.0,
        memory_coupling=0.04,
        adaptation_coupling=0.08,
        prediction_rate=0.09,
        parameter_rate=0.001,
    )
    probe_template = Dynamics(**vars_from_slots(stable))
    brain.add_neuron("A", dynamics=stable, labels={"sensor"})
    brain.add_neuron("B", dynamics=Dynamics(**vars_from_slots(stable)), labels={"sensor", "readout"})
    link = brain.connect("A", "B", weight=0.04, learning_rate=0.025)
    initial_weight = link.weight
    initial_cued_response = _probe_cued_response(initial_weight, probe_template)

    for _ in range(cycles):
        brain.step({"A": 1.0})
        brain.step({"B": 1.0})
        brain.step()

    return {
        "cycles": cycles,
        "initial_weight": initial_weight,
        "final_weight": link.weight,
        "initial_cued_response": initial_cued_response,
        "final_cued_response": _probe_cued_response(link.weight, probe_template),
        "b_memory_frames": len(brain.neurons["B"].memory),
        "ticks": brain.tick,
    }


def _probe_cued_response(weight: float, dynamics: Dynamics) -> float:
    """Misst A -> B in einem frischen Zustand, damit Restaktivität nicht täuscht."""

    probe = NVBBrain(
        BrainConfig(seed=101, structural_interval=0, enable_neurogenesis=False)
    )
    probe.add_neuron("A", dynamics=Dynamics(**vars_from_slots(dynamics)))
    probe.add_neuron("B", dynamics=Dynamics(**vars_from_slots(dynamics)))
    probe.connect("A", "B", weight=weight, frozen=True)
    probe.step({"A": 1.0})
    return probe.step().outputs["B"]


def vars_from_slots(instance: object) -> dict[str, float]:
    return {
        name: getattr(instance, name)
        for name in instance.__dataclass_fields__  # type: ignore[attr-defined]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NVB-Experimente")
    parser.add_argument("--cycles", type=int, default=160)
    args = parser.parse_args()
    for name, value in temporal_association(args.cycles).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
