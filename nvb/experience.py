"""Geschlossener NVB-Erfahrungszyklus fuer handelnde Umgebungen.

Das Modul verwendet weder ein klassisches neuronales Netz noch Q-Tabellen oder
Backpropagation. Wahrnehmungen, Situationen, Handlungen und Folgen sind echte
Knoten im bestehenden NVB-Graphen. Jedes Handlungspfad-Neuron verdichtet seine
eigenen beobachteten Folgen und seinen eigenen Vorhersagefehler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from .brain import NVBBrain
from .model import VirtualNeuron, clamp


@dataclass(frozen=True, slots=True)
class ExperienceConfig:
    """Lokale Grenzen und Triebkraefte des Erfahrungslernens."""

    curiosity: float = 0.28
    similarity_floor: float = 0.18
    recall_limit: int = 192
    temporal_horizon: int = 24
    temporal_decay: float = 0.82
    temporal_credit_rate: float = 0.22
    max_percepts: int = 1024
    max_path_neurons: int = 8192
    predicted_feature_limit: int = 16
    stagnation_cost: float = 0.035
    unfinished_terminal_cost: float = 0.12
    novelty_drive: float = 0.045
    neural_tick_interval: int = 1
    milestone_horizon: int = 96
    milestone_credit_rate: float = 0.10
    milestone_decay: float = 0.97
    prospective_weight: float = 0.38
    information_gain_scale: float = 0.18
    turn_loop_cost: float = 0.24
    turn_reversal_cost: float = 0.85
    repeated_situation_action_cost: float = 0.92
    failed_action_cost: float = 0.24
    failed_repeat_cost: float = 0.78
    route_weight: float = 0.92
    route_similarity_floor: float = 0.24
    route_loop_penalty: float = 0.62
    max_route_neurons: int = 24000
    immediate_risk_scale: float = 10.0


@dataclass(frozen=True, slots=True)
class DeliberationCandidate:
    """Ein innerlich bewerteter Handlungsentwurf, noch ohne Ausfuehrung."""

    action: str
    expected_outcome: float
    prospective_value: float
    route_value: float
    suppressed_route_value: float
    immediate_risk_cost: float
    information_gain: float
    loop_cost: float
    total_score: float
    confidence: float
    uncertainty: float


@dataclass(frozen=True, slots=True)
class DeliberationTrace:
    """Nachvollziehbare momentane Abwaegung des NVB."""

    situation_key: str
    focus: tuple[str, ...]
    intent: str
    decision_margin: float
    confidence: float
    reasons: tuple[str, ...]
    candidates: tuple[DeliberationCandidate, ...]

    def compact(self) -> str:
        candidates = ",".join(
            f"{item.action}:{item.total_score:.3f}"
            f"(folge={item.expected_outcome:.3f},zukunft={item.prospective_value:.3f},"
            f"route={item.route_value:.3f},risikogrenze={item.suppressed_route_value:.3f},"
            f"risikokosten={item.immediate_risk_cost:.3f},"
            f"neugier={item.information_gain:.3f},"
            f"schleife={item.loop_cost:.3f})"
            for item in self.candidates
        )
        return (
            f"situation={self.situation_key} intent={self.intent}"
            f" sicherheit={self.confidence:.3f} konflikt={self.decision_margin:.3f}"
            f" gruende={','.join(self.reasons) or 'keine'}"
            f" fokus={';'.join(self.focus) or '-'} kandidaten={candidates}"
        )


@dataclass(frozen=True, slots=True)
class ReflectionTrace:
    """Vergleich zwischen eigener Erwartung und beobachteter Folge."""

    intent: str
    expected_outcome: float
    observed_outcome: float
    prediction_error: float
    transition_surprise: float
    state_changed: bool
    status: str

    def compact(self) -> str:
        return (
            f"intent={self.intent} erwartet={self.expected_outcome:.3f}"
            f" beobachtet={self.observed_outcome:.3f}"
            f" fehler={self.prediction_error:.3f}"
            f" ueberraschung={self.transition_surprise:.3f}"
            f" veraenderung={int(self.state_changed)} status={self.status}"
        )


@dataclass(frozen=True, slots=True)
class ActionPrediction:
    action: str
    expected_outcome: float
    uncertainty: float
    confidence: float
    evidence: float
    predicted_features: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExperienceDecision:
    action: str
    context: tuple[str, ...]
    path_id: str
    prediction: ActionPrediction
    exploratory: bool
    deliberation: DeliberationTrace
    intention_id: str
    expectation_id: str


@dataclass(frozen=True, slots=True)
class ExperienceOutcome:
    observation: object
    reward: float
    done: bool = False
    info: str = ""


@dataclass(frozen=True, slots=True)
class LearningReport:
    action: str
    bounded_outcome: float
    predicted_outcome: float
    prediction_error: float
    transition_surprise: float
    path_experiences: int
    path_confidence: float
    new_consequences: int
    credited_paths: int
    done: bool
    reflection: ReflectionTrace


@dataclass(frozen=True, slots=True)
class EpisodeReport:
    steps: int
    total_reward: float
    completed: bool
    actions: tuple[str, ...]
    mean_abs_prediction_error: float
    thoughts: tuple[DeliberationTrace, ...] = ()
    reflections: tuple[ReflectionTrace, ...] = ()


@dataclass(frozen=True, slots=True)
class _EpisodeTraceStep:
    path_id: str
    action: str
    context: tuple[str, ...]
    next_context: tuple[str, ...]


class ExperienceEnvironment(Protocol):
    """Kleine, absichtlich bibliotheksfreie Bruecke zu einer Umgebung."""

    def reset(self) -> object: ...

    def available_actions(self) -> Sequence[str]: ...

    def act(self, action: str) -> ExperienceOutcome: ...


class ExperienceAgent:
    """Laesst den NVB-Graphen Vermutungen bilden, handeln und Folgen lernen."""

    def __init__(
        self,
        brain: NVBBrain,
        config: ExperienceConfig | None = None,
    ) -> None:
        self.brain = brain
        self.config = config or ExperienceConfig()
        if self.config.recall_limit <= 0:
            raise ValueError("recall_limit muss positiv sein")
        if self.config.temporal_horizon < 0:
            raise ValueError("temporal_horizon darf nicht negativ sein")
        if self.config.max_path_neurons <= 0:
            raise ValueError("max_path_neurons muss positiv sein")
        if self.config.neural_tick_interval <= 0:
            raise ValueError("neural_tick_interval muss positiv sein")
        if self.config.milestone_horizon <= 0:
            raise ValueError("milestone_horizon muss positiv sein")
        if self.config.max_route_neurons <= 0:
            raise ValueError("max_route_neurons muss positiv sein")
        # Nur Pfade, die den wahrgenommenen Zustand tatsaechlich veraendert
        # haben, koennen spaeter zeitliche Ursachenspur erhalten.
        self._recent_paths: list[tuple[str, bool]] = []
        self._milestone_paths: list[str] = []
        self._episode_trace: list[_EpisodeTraceStep] = []
        self._decision_history: list[
            tuple[tuple[str, ...], str, tuple[str, ...]]
        ] = []
        self._neural_events = 0
        # Handlungspfade werden beim Laden einmal nach Aktionsname geordnet.
        # Eine Entscheidung muss dadurch nicht fuer jede moegliche Aktion den
        # gesamten, spaeter sehr grossen NVB-Graphen erneut durchsuchen.
        self._paths_by_action: dict[str, set[str]] = {}
        self._paths_by_context_feature: dict[tuple[str, str], set[str]] = {}
        self._causal_paths_by_feature: dict[tuple[str, str], set[str]] = {}
        self._causal_path_features: dict[str, tuple[str, ...]] = {}
        self._routes_by_action: dict[str, set[str]] = {}
        self._routes_by_feature: dict[tuple[str, str], set[str]] = {}
        for neuron in self.brain.neurons.values():
            if "experience_path" in neuron.labels:
                self._index_causal_path(neuron)
            elif "experience_route" in neuron.labels:
                self._index_route(neuron)

    def predict(
        self, observation: object, actions: Sequence[str]
    ) -> tuple[ActionPrediction, ...]:
        context = encode_observation(observation, limit=self.config.max_percepts)
        choices = _clean_actions(actions)
        return tuple(self._prediction(context, action) for action in choices)

    def decide(
        self,
        observation: object,
        actions: Sequence[str],
        *,
        explore: bool = True,
        record: bool = True,
    ) -> ExperienceDecision:
        """Waehlt aus lokalen Folgenvorhersagen genau eine Handlung.

        Unbekannte Pfade erzeugen Unsicherheit. Im Lernbetrieb wirkt diese als
        eigener Neugierdruck; im Pruefbetrieb zaehlt nur die erwartete Folge.
        """

        context = encode_observation(observation, limit=self.config.max_percepts)
        choices = _clean_actions(actions)
        predictions = [self._prediction(context, action) for action in choices]
        scored: list[tuple[float, float, ActionPrediction, DeliberationCandidate]] = []
        signature = "\x1f".join(context)
        for prediction in predictions:
            information_gain = (
                self.config.curiosity
                * self.config.information_gain_scale
                * prediction.uncertainty
                if explore
                else 0.0
            )
            future = self._prospective_value(context, prediction.action, choices)
            loop_cost = self._turn_loop_cost(context, prediction.action)
            loop_cost += self._observed_cycle_cost(context, prediction.action)
            raw_route_value = self._route_guidance(context, prediction.action)
            route_value, suppressed_route_value = _apply_immediate_risk_gate(
                prediction.expected_outcome,
                prediction.confidence,
                raw_route_value,
            )
            immediate_risk_cost = _immediate_risk_cost(
                prediction.expected_outcome,
                prediction.confidence,
                self.config.immediate_risk_scale,
            )
            total_score = (
                prediction.expected_outcome
                + information_gain
                + self.config.prospective_weight * future
                + self.config.route_weight * route_value
                - loop_cost
                - immediate_risk_cost
            )
            candidate = DeliberationCandidate(
                action=prediction.action,
                expected_outcome=prediction.expected_outcome,
                prospective_value=future,
                route_value=route_value,
                suppressed_route_value=suppressed_route_value,
                immediate_risk_cost=immediate_risk_cost,
                information_gain=information_gain,
                loop_cost=loop_cost,
                total_score=total_score,
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
            )
            # Kein Zufallswurf: derselbe Zustand ergibt dieselbe Rangfolge.
            tie = _fnv1a64(signature + "\x1e" + prediction.action) / 2**64 * 1e-9
            scored.append(
                (
                    total_score,
                    tie,
                    prediction,
                    candidate,
                )
            )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = scored[0][2]
        ranked_candidates = tuple(item[3] for item in scored)
        margin = (
            scored[0][0] - scored[1][0]
            if len(scored) > 1
            else abs(scored[0][0]) + 0.25
        )
        decision_confidence = clamp(
            0.55 * chosen.confidence
            + 0.30 * (1.0 - chosen.uncertainty)
            + 0.15 * min(1.0, max(0.0, margin)),
            0.0,
            1.0,
        )
        deliberation = DeliberationTrace(
            situation_key=f"{_fnv1a64(signature):016x}",
            focus=_deliberation_focus(context),
            intent=chosen.action,
            decision_margin=margin,
            confidence=decision_confidence,
            reasons=_deliberation_reasons(ranked_candidates, margin, explore),
            candidates=ranked_candidates,
        )

        path_id = ""
        intention_id = ""
        expectation_id = ""
        if record:
            situation_id = self._ensure_situation(context)
            action_id = self._ensure_action(chosen.action)
            path_id = self._ensure_path(situation_id, action_id, context, chosen.action)
            intention_id, expectation_id = self._record_deliberation(
                situation_id,
                action_id,
                path_id,
                deliberation,
                chosen,
            )
            external = {path_id: 1.0, action_id: 0.85}
            external[intention_id] = 0.72
            external[expectation_id] = 0.58
            for feature in context:
                external[self._ensure_percept(feature)] = 0.65
            self._advance_neural_dynamics(external)
            self._consolidate_paths(protect=path_id)
        return ExperienceDecision(
            action=chosen.action,
            context=context,
            path_id=path_id,
            prediction=chosen,
            exploratory=explore and chosen.uncertainty > 0.08,
            deliberation=deliberation,
            intention_id=intention_id,
            expectation_id=expectation_id,
        )

    def reflect(
        self,
        decision: ExperienceDecision,
        outcome: ExperienceOutcome,
    ) -> ReflectionTrace:
        """Prueft eine Absicht gegen ihre Folge, ohne zwingend zu lernen.

        Dadurch besitzt auch ein strikt read-only ausgefuehrter Test eine
        nachvollziehbare Selbstpruefung. Nur :meth:`learn` schreibt daraus
        neue Reflexionsneuronen in den Graphen.
        """

        reflection, next_context = self._assess_outcome(decision, outcome)
        self._remember_decision(decision, next_context)
        return reflection

    def learn(
        self,
        decision: ExperienceDecision,
        outcome: ExperienceOutcome,
    ) -> LearningReport:
        """Schliesst die Schleife erst nach der wirklich beobachteten Folge."""

        path = self.brain.neurons.get(decision.path_id)
        if path is None or "experience_path" not in path.labels:
            raise ValueError("Die Entscheidung gehoert nicht zu diesem NVB-Zustand")
        current_signature = "\x1f".join(decision.context)
        current_situation = self.brain.neurons.get(
            _text_id("experience:situation", current_signature)
        )
        if current_situation is not None:
            current_situation.state.experience_count += 1

        reflection, next_context = self._assess_outcome(decision, outcome)
        self._remember_decision(decision, next_context)
        bounded = reflection.observed_outcome
        prediction_error = reflection.prediction_error
        transition_surprise = reflection.transition_surprise

        self._record_direct_outcome(path, bounded, prediction_error)
        self._record_causal_possibilities(decision.context, decision.action, bounded)
        self._record_forecast_accuracy(
            path, clamp(1.0 - abs(prediction_error), 0.0, 1.0)
        )
        new_consequences = self._record_consequences(path, next_context, outcome.done)
        credited = self._credit_recent_paths(bounded, outcome.done)
        credited += self._credit_milestone_paths(bounded, outcome.done)
        self._episode_trace.append(
            _EpisodeTraceStep(
                path.neuron_id,
                decision.action,
                decision.context,
                next_context,
            )
        )
        if outcome.done:
            credited += self._consolidate_episode_route(success=bounded > 0.0)
        outcome_id = self._ensure_outcome(bounded, outcome.done)
        self._update_outcome_connection(path.neuron_id, outcome_id, bounded)
        self._record_reflection(decision, reflection, outcome_id)

        external = {path.neuron_id: 0.45, outcome_id: 1.0}
        for feature in next_context:
            external[self._ensure_percept(feature)] = 0.55
        self._advance_neural_dynamics(external)
        # Der elektrische Tick darf die explizite Folgeueberraschung nicht
        # verdecken; sie bleibt die lokale Plastizitaetsmarke dieses Pfads.
        path.state.surprise = prediction_error
        path.state.plastic_pressure = clamp(
            0.78 * path.state.plastic_pressure
            + 0.14 * abs(prediction_error)
            + 0.08 * transition_surprise,
            0.0,
            2.0,
        )

        if outcome.done:
            self._recent_paths.clear()
            self._milestone_paths.clear()
            self._episode_trace.clear()
        else:
            self._recent_paths.append(
                (path.neuron_id, next_context != decision.context)
            )
            if len(self._recent_paths) > self.config.temporal_horizon:
                del self._recent_paths[
                    : len(self._recent_paths) - self.config.temporal_horizon
                ]
            if self._is_long_term_milestone(decision.context, next_context):
                path.labels.add("long_term_milestone")
                if not self._milestone_paths or self._milestone_paths[-1] != path.neuron_id:
                    self._milestone_paths.append(path.neuron_id)
                if len(self._milestone_paths) > self.config.milestone_horizon:
                    del self._milestone_paths[
                        : len(self._milestone_paths) - self.config.milestone_horizon
                    ]
        return LearningReport(
            action=decision.action,
            bounded_outcome=bounded,
            predicted_outcome=decision.prediction.expected_outcome,
            prediction_error=prediction_error,
            transition_surprise=transition_surprise,
            path_experiences=path.state.experience_count,
            path_confidence=path.state.experience_confidence,
            new_consequences=new_consequences,
            credited_paths=credited,
            done=outcome.done,
            reflection=reflection,
        )

    def run_episode(
        self,
        environment: ExperienceEnvironment,
        *,
        max_steps: int = 512,
        explore: bool = True,
        learn: bool = True,
    ) -> EpisodeReport:
        if max_steps <= 0:
            raise ValueError("max_steps muss positiv sein")
        self.reset_short_term_memory()
        observation = environment.reset()
        actions_taken: list[str] = []
        errors: list[float] = []
        thoughts: list[DeliberationTrace] = []
        reflections: list[ReflectionTrace] = []
        total_reward = 0.0
        completed = False
        for _ in range(max_steps):
            decision = self.decide(
                observation,
                environment.available_actions(),
                explore=explore,
                record=learn,
            )
            outcome = environment.act(decision.action)
            report = self.learn(decision, outcome) if learn else None
            reflection = (
                report.reflection if report is not None else self.reflect(decision, outcome)
            )
            actions_taken.append(decision.action)
            thoughts.append(decision.deliberation)
            reflections.append(reflection)
            if report is not None:
                errors.append(abs(report.prediction_error))
            total_reward += float(outcome.reward)
            observation = outcome.observation
            if outcome.done:
                completed = True
                break
        if not learn:
            self.reset_short_term_memory()
        return EpisodeReport(
            steps=len(actions_taken),
            total_reward=total_reward,
            completed=completed,
            actions=tuple(actions_taken),
            mean_abs_prediction_error=(sum(errors) / len(errors) if errors else 0.0),
            thoughts=tuple(thoughts),
            reflections=tuple(reflections),
        )

    def reset_short_term_memory(self) -> None:
        self._recent_paths.clear()
        self._milestone_paths.clear()
        self._episode_trace.clear()
        self._decision_history.clear()

    def _remember_decision(
        self,
        decision: ExperienceDecision,
        next_context: tuple[str, ...],
    ) -> None:
        self._decision_history.append(
            (decision.context, decision.action, next_context)
        )
        limit = max(12, self.config.temporal_horizon * 2)
        if len(self._decision_history) > limit:
            del self._decision_history[: len(self._decision_history) - limit]

    def _observed_cycle_cost(self, context: tuple[str, ...], action: str) -> float:
        """Erkennt eine im laufenden Erleben bereits wiederholte Entscheidung."""

        for previous, previous_action, _ in reversed(self._decision_history):
            if previous == context and previous_action == action:
                return self.config.repeated_situation_action_cost
        return 0.0

    def _assess_outcome(
        self,
        decision: ExperienceDecision,
        outcome: ExperienceOutcome,
    ) -> tuple[ReflectionTrace, tuple[str, ...]]:
        if not math.isfinite(float(outcome.reward)):
            raise ValueError("Die beobachtete Belohnung muss endlich sein")
        next_context = encode_observation(
            outcome.observation, limit=self.config.max_percepts
        )
        bounded = _bounded_outcome(float(outcome.reward))
        next_signature = "\x1f".join(next_context)
        next_situation = self.brain.neurons.get(
            _text_id("experience:situation", next_signature)
        )
        next_visits = (
            next_situation.state.experience_count if next_situation is not None else 0
        )
        if (
            abs(outcome.reward) < 1e-12
            and not outcome.done
            and next_context != decision.context
        ):
            bounded += self.config.novelty_drive / (1.0 + math.sqrt(next_visits))
        if (
            abs(outcome.reward) < 1e-12
            and next_context == decision.context
            and not outcome.done
        ):
            bounded -= self.config.stagnation_cost
        if (
            "action-feedback.effect=failed" in next_context
            or "orientation.last-effect=interaction-failed" in next_context
        ):
            bounded -= self.config.failed_action_cost
        if abs(outcome.reward) < 1e-12 and outcome.done:
            bounded -= self.config.unfinished_terminal_cost
        bounded = clamp(bounded, -1.0, 1.0)
        prediction_error = bounded - decision.prediction.expected_outcome
        transition_surprise = 1.0 - _overlap(
            set(decision.prediction.predicted_features), set(next_context)
        )
        if abs(prediction_error) <= 0.20:
            status = "confirmed"
        elif (
            abs(bounded) > 0.05
            and abs(decision.prediction.expected_outcome) > 0.05
            and bounded * decision.prediction.expected_outcome < 0.0
        ):
            status = "contradicted"
        elif prediction_error > 0.0:
            status = "better-than-expected"
        else:
            status = "worse-than-expected"
        return (
            ReflectionTrace(
                intent=decision.action,
                expected_outcome=decision.prediction.expected_outcome,
                observed_outcome=bounded,
                prediction_error=prediction_error,
                transition_surprise=transition_surprise,
                state_changed=next_context != decision.context,
                status=status,
            ),
            next_context,
        )

    def _record_deliberation(
        self,
        situation_id: str,
        action_id: str,
        path_id: str,
        trace: DeliberationTrace,
        prediction: ActionPrediction,
    ) -> tuple[str, str]:
        intention_id = _compound_id(
            "experience:intention", path_id, trace.intent
        )
        intention = self.brain.neurons.get(intention_id)
        if intention is None:
            intention = self.brain.add_neuron(
                intention_id,
                labels={
                    "experience",
                    "experience_metacognition",
                    "experience_intention",
                    "experience_action:" + trace.intent.encode("utf-8").hex(),
                    "experience_parent:" + path_id.encode("utf-8").hex(),
                },
                memory_capacity=48,
            )
            self.brain.connect(
                situation_id, intention_id, weight=0.24,
                learning_rate=0.0, frozen=True,
            )
            self.brain.connect(
                action_id, intention_id, weight=0.20,
                learning_rate=0.0, frozen=True,
            )
            self.brain.connect(
                intention_id, path_id, weight=0.22,
                learning_rate=0.0, frozen=True,
            )
        for reason in trace.reasons:
            intention.labels.add("deliberation_reason:" + reason)
        intention.state.prediction = prediction.expected_outcome
        intention.state.activation = trace.confidence
        intention.state.trace = trace.decision_margin

        expectation_kind = (
            "positive"
            if prediction.expected_outcome > 0.05
            else "negative"
            if prediction.expected_outcome < -0.05
            else "uncertain"
        )
        expectation_id = _compound_id(
            "experience:expectation", intention_id, expectation_kind
        )
        expectation = self.brain.neurons.get(expectation_id)
        if expectation is None:
            expectation = self.brain.add_neuron(
                expectation_id,
                labels={
                    "experience",
                    "experience_metacognition",
                    "experience_expectation",
                    f"expectation:{expectation_kind}",
                    "experience_parent:" + intention_id.encode("utf-8").hex(),
                    "experience_parent:" + path_id.encode("utf-8").hex(),
                },
                memory_capacity=40,
            )
            self.brain.connect(
                intention_id, expectation_id, weight=0.20,
                learning_rate=0.0, frozen=True,
            )
        expectation.state.prediction = prediction.expected_outcome
        expectation.state.experience_count += 1
        expectation.state.experience_confidence = trace.confidence
        return intention_id, expectation_id

    def _record_reflection(
        self,
        decision: ExperienceDecision,
        trace: ReflectionTrace,
        outcome_id: str,
    ) -> None:
        if not decision.intention_id or not decision.expectation_id:
            return
        reflection_id = _compound_id(
            "experience:reflection", decision.intention_id, trace.status
        )
        reflection = self.brain.neurons.get(reflection_id)
        if reflection is None:
            reflection = self.brain.add_neuron(
                reflection_id,
                labels={
                    "experience",
                    "experience_metacognition",
                    "experience_reflection",
                    f"reflection:{trace.status}",
                    "experience_parent:"
                    + decision.intention_id.encode("utf-8").hex(),
                    "experience_parent:" + decision.path_id.encode("utf-8").hex(),
                },
                memory_capacity=48,
            )
            self.brain.connect(
                decision.expectation_id, reflection_id, weight=0.24,
                learning_rate=0.0, frozen=True,
            )
        key = (reflection_id, outcome_id)
        if key not in self.brain.connections:
            self.brain.connect(
                reflection_id, outcome_id, weight=trace.observed_outcome,
                learning_rate=0.0, frozen=True,
            )
        state = reflection.state
        state.experience_count += 1
        delta = trace.observed_outcome - state.outcome_mean
        state.outcome_mean += delta / state.experience_count
        state.outcome_m2 += delta * (trace.observed_outcome - state.outcome_mean)
        state.prediction = trace.expected_outcome
        state.surprise = trace.prediction_error
        state.last_outcome = trace.observed_outcome
        state.experience_confidence = clamp(
            state.experience_count / (state.experience_count + 2.0), 0.0, 1.0
        )

    def _advance_neural_dynamics(self, external: Mapping[str, float]) -> None:
        """Takten der globalen Dynamik; lokales Erfahrungslernen bleibt immer aktiv."""

        self._neural_events += 1
        if (
            self.config.neural_tick_interval == 1
            or self._neural_events % self.config.neural_tick_interval == 0
        ):
            self.brain.step(dict(external))

    def _prediction(
        self, context: tuple[str, ...], action: str
    ) -> ActionPrediction:
        context_set = set(context)
        causal_expected, causal_confidence, causal_evidence = (
            self._causal_possibility_prediction(context, action)
        )
        candidates: list[tuple[float, VirtualNeuron]] = []
        for neuron_id in self._recall_path_ids(context, action):
            neuron = self.brain.neurons.get(neuron_id)
            if neuron is None:
                continue
            remembered = set(_path_context(neuron))
            similarity = _overlap(context_set, remembered)
            if similarity < self.config.similarity_floor:
                continue
            candidates.append((similarity, neuron))
        candidates.sort(
            key=lambda item: (
                item[0],
                item[1].state.experience_confidence,
                item[1].state.experience_count,
            ),
            reverse=True,
        )
        # Eine wirklich erlebte identische Situation ist staerker als viele
        # nur aehnliche Analogien. Ohne diese lokale Dominanz koennte z.B. die
        # gute Folge von "vorwaerts" auf freien Feldern eine konkrete
        # Wandsituation ueberstimmen.
        if candidates and candidates[0][0] >= 1.0 - 1e-12:
            candidates = [item for item in candidates if item[0] >= 1.0 - 1e-12]
        candidates = candidates[: self.config.recall_limit]
        if not candidates:
            if causal_evidence > 0.0:
                return ActionPrediction(
                    action,
                    causal_expected,
                    clamp(1.0 - causal_confidence, 0.0, 1.0),
                    causal_confidence,
                    causal_evidence,
                    (),
                )
            return ActionPrediction(action, 0.0, 1.0, 0.0, 0.0, ())

        weighted = 0.0
        value_sum = 0.0
        variance_sum = 0.0
        evidence = 0.0
        feature_support: dict[str, float] = {}
        for similarity, neuron in candidates:
            state = neuron.state
            local_evidence = math.sqrt(max(1, state.experience_count))
            weight = similarity * similarity * (0.35 + state.experience_confidence)
            weight *= local_evidence
            weighted += weight
            value_sum += weight * state.outcome_mean
            deviation = (
                state.outcome_m2 / (state.experience_count - 1)
                if state.experience_count > 1
                else 1.0
            )
            variance_sum += weight * max(0.0, deviation)
            evidence += similarity * state.experience_count
            for feature, probability in self._predicted_consequences(neuron):
                feature_support[feature] = feature_support.get(feature, 0.0) + (
                    weight * probability
                )
        expected = value_sum / weighted if weighted else 0.0
        variance = variance_sum / weighted if weighted else 1.0
        confidence = clamp(
            (evidence / (evidence + 2.0)) / (1.0 + math.sqrt(variance)),
            0.0,
            1.0,
        )
        uncertainty = clamp(1.0 - confidence, 0.0, 1.0)
        if causal_evidence > 0.0:
            causal_weight = 1.5 * math.sqrt(causal_evidence) * (
                0.35 + causal_confidence
            )
            expected = (
                expected * weighted + causal_expected * causal_weight
            ) / (weighted + causal_weight)
            evidence += causal_evidence
            confidence = max(confidence, 0.85 * causal_confidence)
            uncertainty = clamp(1.0 - confidence, 0.0, 1.0)
            # Mehrfach bestaetigte, aktionsbezogene Voraussetzungen sind
            # spezifischer als eine bloss aehnliche Gesamtsituation. Dadurch
            # kann z.B. "schreiben ohne angefordertes Wort" ebenso wie
            # "pickup ohne Objekt" ein altes positives Muster ueberstimmen.
            if causal_evidence >= 3.0 and causal_confidence >= 0.55:
                expected = 0.82 * causal_expected + 0.18 * expected
        predicted_features = tuple(
            feature
            for feature, support in sorted(
                feature_support.items(), key=lambda item: (-item[1], item[0])
            )
            if support >= 0.42 * weighted
        )[: self.config.predicted_feature_limit]
        return ActionPrediction(
            action,
            expected,
            uncertainty,
            confidence,
            evidence,
            predicted_features,
        )

    def _prospective_value(
        self, context: tuple[str, ...], action: str, actions: tuple[str, ...]
    ) -> float:
        """Bewertet den besten erlernten Folgeschritt in einem inneren Probezug."""

        simulated = _simulate_local_action(context, action)
        if simulated == context:
            return 0.0
        return max(
            (
                self._causal_possibility_prediction(simulated, following)[0]
                for following in actions
            ),
            default=0.0,
        )

    def _turn_loop_cost(self, context: tuple[str, ...], action: str) -> float:
        same_action = (
            f"action-feedback.action={action}" in context
            or f"orientation.last-action={action}" in context
        )
        if same_action and "action-feedback.effect=failed" in context:
            return self.config.failed_repeat_cost
        action_path = _escaped_path_part(action)
        if f"action-cues.{action_path}.kind=turn" not in context:
            return 0.0
        succeeded = (
            "action-feedback.effect=succeeded" in context
            or "orientation.last-effect=turned" in context
        )
        opposite = "right" if action == "left" else "left" if action == "right" else ""
        reversed_last_turn = opposite and (
            f"action-feedback.action={opposite}" in context
            or f"orientation.last-action={opposite}" in context
        )
        # Zwei unmittelbar entgegengesetzte Drehungen stellen denselben
        # Zustand wieder her. Diese allgemeine Aktionsschleife ist auch ohne
        # Lernzugriff direkt aus der beobachteten Folge erkennbar.
        if succeeded and reversed_last_turn:
            return self.config.turn_reversal_cost
        if same_action and succeeded:
            return self.config.turn_loop_cost
        if succeeded:
            return 0.35 * self.config.turn_loop_cost
        return 0.0

    def _route_guidance(self, context: tuple[str, ...], action: str) -> float:
        """Liest verdichtete erfolgreiche Wege als lokale Handlungsresonanz."""

        features = _route_features(context)
        if not features:
            return 0.0
        current = set(features)
        candidate_ids: set[str] = set()
        for feature in features:
            candidate_ids.update(self._routes_by_feature.get((action, feature), ()))
        if not candidate_ids:
            candidate_ids.update(self._routes_by_action.get(action, ()))
        matches: list[tuple[float, VirtualNeuron]] = []
        for neuron_id in candidate_ids:
            neuron = self.brain.neurons.get(neuron_id)
            if neuron is None:
                continue
            similarity = _overlap(current, set(_route_context(neuron)))
            if similarity >= self.config.route_similarity_floor:
                matches.append((similarity, neuron))
        matches.sort(
            key=lambda item: (
                item[0],
                item[1].state.experience_confidence,
                item[1].state.experience_count,
            ),
            reverse=True,
        )
        if matches and matches[0][0] >= 1.0 - 1e-12:
            matches = [item for item in matches if item[0] >= 1.0 - 1e-12]
        weighted = value = 0.0
        for similarity, neuron in matches[: self.config.recall_limit]:
            confidence = neuron.state.experience_confidence
            weight = similarity * similarity * (0.25 + confidence)
            weight *= math.sqrt(max(1, neuron.state.experience_count))
            weighted += weight
            value += weight * neuron.state.outcome_mean
        if weighted <= 0.0:
            return 0.0
        return clamp(value / weighted, -1.0, 1.0)

    def _consolidate_episode_route(self, *, success: bool) -> int:
        """Entfernt selbst erlebte Schleifen und bewertet den Restweg.

        Es wird keine ideale Route von aussen verwendet. Das NVB vergleicht
        ausschliesslich seine eigenen Episodenspuren: Eine Handlung erhaelt
        umso mehr Resonanz, je weniger Schritte danach bis zum selbst
        erreichten Ziel uebrig waren. Schleifen werden als solche gespeichert
        und lokal abgeschwaecht.
        """

        if not self._episode_trace:
            return 0
        kept: list[_EpisodeTraceStep] = []
        discarded: list[_EpisodeTraceStep] = []
        state_signatures = [_route_state_signature(self._episode_trace[0].context)]
        for step in self._episode_trace:
            following = _route_state_signature(step.next_context)
            try:
                repeated_at = state_signatures.index(following)
            except ValueError:
                kept.append(step)
                state_signatures.append(following)
                continue
            discarded.extend(kept[repeated_at:])
            discarded.append(step)
            del kept[repeated_at:]
            del state_signatures[repeated_at + 1 :]

        updated = 0
        for step in discarded:
            self._update_route_memory(
                step.context,
                step.action,
                -self.config.route_loop_penalty,
                label="route_loop",
            )
            updated += 1
        if success:
            route_length = max(1, len(kept))
            for index, step in enumerate(kept):
                remaining = route_length - index
                # Kurze selbst gefundene Restwege setzen sich gegen lange,
                # ebenfalls erfolgreiche Umwege durch.
                quality = 1.0 / (1.0 + 0.18 * (remaining - 1))
                self._update_route_memory(
                    step.context,
                    step.action,
                    quality,
                    label="route_success",
                )
                updated += 1
        elif kept:
            for step in kept[-min(6, len(kept)) :]:
                self._update_route_memory(
                    step.context,
                    step.action,
                    -0.35,
                    label="route_unfinished",
                )
                updated += 1
        self._consolidate_route_neurons()
        return updated

    def _update_route_memory(
        self,
        context: tuple[str, ...],
        action: str,
        quality: float,
        *,
        label: str,
    ) -> None:
        features = _route_features(context)
        if not features:
            return
        signature = "\x1f".join(features)
        neuron_id = _compound_id("experience:route", signature, action)
        neuron = self.brain.neurons.get(neuron_id)
        if neuron is None:
            neuron = self.brain.add_neuron(
                neuron_id,
                labels={
                    "experience",
                    "experience_route",
                    "experience_action:" + action.encode("utf-8").hex(),
                    "experience_route_context:" + signature.encode("utf-8").hex(),
                },
                memory_capacity=48,
            )
            self._index_route(neuron)
        neuron.labels.add(label)
        state = neuron.state
        state.experience_count += 1
        delta = quality - state.outcome_mean
        state.outcome_mean += delta / state.experience_count
        state.outcome_m2 += delta * (quality - state.outcome_mean)
        state.last_outcome = quality
        deviation = (
            math.sqrt(max(0.0, state.outcome_m2 / (state.experience_count - 1)))
            if state.experience_count > 1
            else 1.0
        )
        state.experience_confidence = clamp(
            (state.experience_count / (state.experience_count + 1.5))
            / (1.0 + deviation),
            0.0,
            1.0,
        )

    def _index_route(self, neuron: VirtualNeuron) -> None:
        action = _label_text(neuron, "experience_action:")
        if action is None:
            return
        self._routes_by_action.setdefault(action, set()).add(neuron.neuron_id)
        for feature in _route_context(neuron):
            self._routes_by_feature.setdefault((action, feature), set()).add(
                neuron.neuron_id
            )

    def _consolidate_route_neurons(self) -> None:
        route_ids = {
            neuron_id
            for neuron_id, neuron in self.brain.neurons.items()
            if "experience_route" in neuron.labels
        }
        excess = len(route_ids) - self.config.max_route_neurons
        if excess <= 0:
            return
        ranked = sorted(
            route_ids,
            key=lambda neuron_id: (
                self.brain.neurons[neuron_id].state.experience_confidence,
                abs(self.brain.neurons[neuron_id].state.outcome_mean),
                self.brain.neurons[neuron_id].state.experience_count,
            ),
        )
        for neuron_id in ranked[:excess]:
            neuron = self.brain.neurons[neuron_id]
            action = _label_text(neuron, "experience_action:")
            if action is not None:
                self._routes_by_action.get(action, set()).discard(neuron_id)
                for feature in _route_context(neuron):
                    self._routes_by_feature.get((action, feature), set()).discard(
                        neuron_id
                    )
            self.brain.remove_neuron(neuron_id)

    def _causal_possibility_prediction(
        self, context: tuple[str, ...], action: str
    ) -> tuple[float, float, float]:
        features = _causal_features(context, action)
        weighted = value = evidence = 0.0
        contributors: list[tuple[float, float, float]] = []
        feature_groups = (
            (action, features, 1.0),
            ("*", _shared_causal_features(context, action), 1.8),
        )
        for action_key, group, group_weight in feature_groups:
            for feature in group:
                neuron_id = _compound_id(
                    "experience:possibility", action_key, feature
                )
                neuron = self.brain.neurons.get(neuron_id)
                if neuron is None:
                    continue
                relation_weight = (
                    2.5 if feature.startswith("action-relation:") else 1.0
                )
                weight = math.sqrt(max(1, neuron.state.experience_count)) * (
                    0.25 + neuron.state.experience_confidence
                )
                weight *= group_weight * relation_weight
                contributors.append(
                    (
                        neuron.state.outcome_mean,
                        weight,
                        group_weight
                        * relation_weight
                        * neuron.state.experience_count,
                    )
                )

        if contributors:
            # Viele Wahrnehmungsmerkmale beschreiben nur den gemeinsamen
            # Hintergrund aller Handlungen. Ihr Folgenmittel liegt nahe am
            # lokalen Median und darf eine wenige, aber stark unterscheidende
            # Kausalbeziehung nicht verwässern. Abweichung vom Median wirkt
            # deshalb als lokal gelernte Selektivität. Es werden weder
            # Feldnamen noch Domänenbedeutungen fest codiert.
            ordered = sorted(item[0] for item in contributors)
            middle = len(ordered) // 2
            baseline = (
                ordered[middle]
                if len(ordered) % 2
                else 0.5 * (ordered[middle - 1] + ordered[middle])
            )
            for outcome_mean, base_weight, local_evidence in contributors:
                selectivity = 0.15 + 4.0 * abs(outcome_mean - baseline)
                selective_weight = base_weight * selectivity
                weighted += selective_weight
                value += selective_weight * outcome_mean
                evidence += local_evidence

        # Vorhandene Modelle besitzen noch keine Possibility-Neuronen. Ihre
        # alten Handlungspfade werden deshalb direkt als Startwissen gelesen.
        if weighted <= 0.0 and features:
            current = set(features)
            matches: list[tuple[float, VirtualNeuron]] = []
            candidate_ids: set[str] = set()
            for feature in current:
                candidate_ids.update(
                    self._causal_paths_by_feature.get((action, feature), ())
                )
            for neuron_id in candidate_ids:
                neuron = self.brain.neurons.get(neuron_id)
                if neuron is None:
                    continue
                remembered = set(self._causal_path_features.get(neuron_id, ()))
                similarity = _overlap(current, remembered)
                if similarity > 0.0:
                    matches.append((similarity, neuron))
            matches.sort(
                key=lambda item: (
                    item[0], item[1].state.experience_confidence,
                    item[1].state.experience_count,
                ),
                reverse=True,
            )
            for similarity, neuron in matches[:64]:
                weight = similarity * math.sqrt(max(1, neuron.state.experience_count))
                weight *= 0.25 + neuron.state.experience_confidence
                weighted += weight
                value += weight * neuron.state.outcome_mean
                evidence += similarity * neuron.state.experience_count
        if weighted <= 0.0:
            return 0.0, 0.0, 0.0
        confidence = clamp(evidence / (evidence + 2.0), 0.0, 1.0)
        return value / weighted, confidence, evidence

    def _index_causal_path(self, neuron: VirtualNeuron) -> None:
        action = _label_text(neuron, "experience_action:")
        if action is None:
            return
        self._paths_by_action.setdefault(action, set()).add(neuron.neuron_id)
        path_context = _path_context(neuron)
        for feature in path_context:
            self._paths_by_context_feature.setdefault((action, feature), set()).add(
                neuron.neuron_id
            )
        features = _causal_features(path_context, action)
        self._causal_path_features[neuron.neuron_id] = features
        for feature in features:
            self._causal_paths_by_feature.setdefault((action, feature), set()).add(
                neuron.neuron_id
            )

    def _recall_path_ids(
        self, context: tuple[str, ...], action: str
    ) -> tuple[str, ...]:
        """Ruft lokal passende Pfade ab, statt den ganzen Graphen zu scannen."""

        signature = "\x1f".join(context)
        situation_id = _text_id("experience:situation", signature)
        exact_id = _compound_id("experience:path", situation_id, action)
        if exact_id in self.brain.neurons:
            return (exact_id,)

        buckets = [
            paths
            for feature in context
            if (paths := self._paths_by_context_feature.get((action, feature)))
        ]
        buckets.sort(key=len)
        selected: set[str] = set()
        retrieval_limit = max(self.config.recall_limit * 3, 64)
        for bucket in buckets:
            selected.update(bucket)
            if len(selected) >= retrieval_limit:
                break
        if not selected:
            selected.update(self._paths_by_action.get(action, ()))
        return tuple(sorted(selected))

    def _record_causal_possibilities(
        self, context: tuple[str, ...], action: str, outcome: float
    ) -> None:
        groups = (
            (action, _causal_features(context, action), "action_specific"),
            ("*", _shared_causal_features(context, action), "role_shared"),
        )
        for action_key, features, scope in groups:
            for feature in features:
                neuron_id = _compound_id(
                    "experience:possibility", action_key, feature
                )
                neuron = self.brain.neurons.get(neuron_id)
                if neuron is None:
                    neuron = self.brain.add_neuron(
                        neuron_id,
                        labels={
                            "experience", "experience_possibility", scope,
                            "experience_action:"
                            + action_key.encode("utf-8").hex(),
                            "experience_feature:" + feature.encode("utf-8").hex(),
                        },
                        memory_capacity=32,
                    )
                state = neuron.state
                state.experience_count += 1
                delta = outcome - state.outcome_mean
                state.outcome_mean += delta / state.experience_count
                state.outcome_m2 += delta * (outcome - state.outcome_mean)
                state.experience_confidence = clamp(
                    state.experience_count / (state.experience_count + 2.0),
                    0.0,
                    1.0,
                )

    def _record_forecast_accuracy(
        self, path: VirtualNeuron, accuracy: float
    ) -> None:
        neuron_id = _compound_id("experience:forecast", path.neuron_id, "accuracy")
        forecast = self.brain.neurons.get(neuron_id)
        if forecast is None:
            forecast = self.brain.add_neuron(
                neuron_id,
                labels={
                    "experience", "experience_forecast",
                    "experience_parent:" + path.neuron_id.encode("utf-8").hex(),
                },
                memory_capacity=32,
            )
            self.brain.connect(
                path.neuron_id, neuron_id, weight=0.2,
                learning_rate=0.0, frozen=True,
            )
        state = forecast.state
        state.experience_count += 1
        state.outcome_mean += (accuracy - state.outcome_mean) / state.experience_count
        state.last_outcome = accuracy
        state.experience_confidence = clamp(
            state.experience_count / (state.experience_count + 2.0), 0.0, 1.0
        )
        if accuracy >= 0.8:
            forecast.labels.add("forecast_confirmed")
        else:
            forecast.labels.add("forecast_corrected")

    def _predicted_consequences(
        self, path: VirtualNeuron
    ) -> tuple[tuple[str, float], ...]:
        total = max(1, path.state.experience_count)
        result: list[tuple[str, float]] = []
        parent_label = "experience_parent:" + path.neuron_id.encode("utf-8").hex()
        for neuron in self.brain.neurons.values():
            if "experience_consequence" not in neuron.labels:
                continue
            if parent_label not in neuron.labels:
                continue
            if "experience_consequence_map" in neuron.labels:
                for connection in self.brain.connections.values():
                    if connection.source != neuron.neuron_id:
                        continue
                    target = self.brain.neurons.get(connection.target)
                    if target is None or "experience_percept" not in target.labels:
                        continue
                    feature = _label_text(target, "experience_feature:")
                    if feature is not None:
                        result.append(
                            (feature, clamp(connection.utility / total, 0.0, 1.0))
                        )
                continue
            # Kompatibilitaet mit dem ersten Prototyp: Dort besass jedes
            # einzelne Folgemerkmal noch ein eigenes Zwischenneuron.
            feature = _label_text(neuron, "experience_feature:")
            if feature is not None:
                result.append(
                    (feature, clamp(neuron.state.experience_count / total, 0.0, 1.0))
                )
        result.sort(key=lambda item: (-item[1], item[0]))
        return tuple(result[: self.config.predicted_feature_limit])

    def _record_direct_outcome(
        self, path: VirtualNeuron, outcome: float, prediction_error: float
    ) -> None:
        state = path.state
        state.experience_count += 1
        delta = outcome - state.outcome_mean
        state.outcome_mean += delta / state.experience_count
        state.outcome_m2 += delta * (outcome - state.outcome_mean)
        deviation = (
            math.sqrt(max(0.0, state.outcome_m2 / (state.experience_count - 1)))
            if state.experience_count > 1
            else 1.0
        )
        state.experience_confidence = clamp(
            (state.experience_count / (state.experience_count + 2.0))
            / (1.0 + deviation),
            0.0,
            1.0,
        )
        state.last_outcome = outcome
        state.prediction = state.outcome_mean
        state.surprise = prediction_error

    def _record_consequences(
        self, path: VirtualNeuron, context: tuple[str, ...], done: bool
    ) -> int:
        features = list(context)
        if done:
            features.append("episode=terminal")
        parent_hex = path.neuron_id.encode("utf-8").hex()
        consequence_id = _compound_id(
            "experience:consequence-map", path.neuron_id, "next"
        )
        consequence = self.brain.neurons.get(consequence_id)
        if consequence is None:
            consequence = self.brain.add_neuron(
                consequence_id,
                labels={
                    "experience",
                    "experience_consequence",
                    "experience_consequence_map",
                    "experience_parent:" + parent_hex,
                },
                memory_capacity=32,
            )
            self.brain.connect(
                path.neuron_id,
                consequence_id,
                weight=0.18,
                learning_rate=0.0,
                frozen=True,
            )
        consequence.state.experience_count += 1
        observed_ids: set[str] = set()
        created = 0
        for feature in features:
            feature_id = self._ensure_percept(feature)
            observed_ids.add(feature_id)
            key = (consequence_id, feature_id)
            connection = self.brain.connections.get(key)
            if connection is None:
                connection = self.brain.connect(
                    consequence_id,
                    feature_id,
                    weight=0.0,
                    learning_rate=0.0,
                    frozen=True,
                )
                created += 1
            connection.utility += 1.0
        for connection in self.brain.connections.values():
            if connection.source != consequence_id:
                continue
            connection.weight = clamp(
                0.65 * connection.utility / max(1, path.state.experience_count),
                0.0,
                0.65,
            )
        consequence.state.outcome_mean = len(observed_ids)
        consequence.state.experience_confidence = path.state.experience_confidence
        return created

    def _credit_recent_paths(self, outcome: float, done: bool) -> int:
        if not self._recent_paths or (not done and abs(outcome) < 1e-12):
            return 0
        credited = 0
        seen: set[str] = set()
        for distance, (path_id, changed_state) in enumerate(
            reversed(self._recent_paths), start=1
        ):
            if not changed_state or path_id in seen:
                continue
            seen.add(path_id)
            path = self.brain.neurons.get(path_id)
            if path is None:
                continue
            strength = (
                self.config.temporal_credit_rate
                * self.config.temporal_decay ** distance
            )
            target = outcome * self.config.temporal_decay ** distance
            error = target - path.state.outcome_mean
            path.state.outcome_mean += strength * error
            path.state.last_outcome = target
            path.state.surprise = error
            path.state.plastic_pressure = clamp(
                0.85 * path.state.plastic_pressure + 0.15 * abs(error), 0.0, 2.0
            )
            credited += 1
        return credited

    def _credit_milestone_paths(self, outcome: float, done: bool) -> int:
        """Verbindet weit zurueckliegende Entdeckungen nur mit echtem Erfolg."""

        if not done or outcome <= 0.0 or not self._milestone_paths:
            return 0
        credited = 0
        seen: set[str] = set()
        for distance, path_id in enumerate(reversed(self._milestone_paths), start=1):
            if path_id in seen:
                continue
            seen.add(path_id)
            path = self.brain.neurons.get(path_id)
            if path is None:
                continue
            decay = self.config.milestone_decay ** distance
            target = outcome * decay
            error = target - path.state.outcome_mean
            path.state.outcome_mean += self.config.milestone_credit_rate * decay * error
            path.state.last_outcome = target
            path.state.surprise = error
            path.state.plastic_pressure = clamp(
                0.9 * path.state.plastic_pressure + 0.1 * abs(error), 0.0, 2.0
            )
            path.labels.add("long_term_credited")
            credited += 1
        return credited

    @staticmethod
    def _is_long_term_milestone(
        current: tuple[str, ...], following: tuple[str, ...]
    ) -> bool:
        def integer_feature(context: tuple[str, ...], prefix: str) -> int:
            for feature in context:
                if feature.startswith(prefix):
                    try:
                        return int(feature[len(prefix) :])
                    except ValueError:
                        return -1
            return -1

        known_prefix = "orientation.known-positions="
        if integer_feature(following, known_prefix) > integer_feature(
            current, known_prefix
        ):
            return True
        current_carrying = tuple(
            feature for feature in current if feature.startswith("carrying")
        )
        following_carrying = tuple(
            feature for feature in following if feature.startswith("carrying")
        )
        if current_carrying != following_carrying:
            return True
        return (
            "action-feedback.effect=succeeded" in following
            or "orientation.last-effect=interaction-succeeded" in following
        )

    def _ensure_percept(self, feature: str) -> str:
        neuron_id = _text_id("experience:percept", feature)
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id,
                labels={
                    "experience",
                    "experience_percept",
                    "experience_feature:" + feature.encode("utf-8").hex(),
                },
                memory_capacity=32,
            )
        return neuron_id

    def _ensure_action(self, action: str) -> str:
        neuron_id = _text_id("experience:action", action)
        if neuron_id not in self.brain.neurons:
            self.brain.add_neuron(
                neuron_id,
                labels={
                    "experience",
                    "experience_action",
                    "experience_action:" + action.encode("utf-8").hex(),
                },
                memory_capacity=48,
            )
        return neuron_id

    def _ensure_situation(self, context: tuple[str, ...]) -> str:
        signature = "\x1f".join(context)
        neuron_id = _text_id("experience:situation", signature)
        situation = self.brain.neurons.get(neuron_id)
        if situation is None:
            situation = self.brain.add_neuron(
                neuron_id,
                labels={
                    "experience",
                    "experience_situation",
                    "experience_context:" + signature.encode("utf-8").hex(),
                },
                memory_capacity=40,
            )
            weight = 1.0 / max(1, len(context))
            for feature in context:
                feature_id = self._ensure_percept(feature)
                self.brain.connect(
                    feature_id,
                    neuron_id,
                    weight=weight,
                    learning_rate=0.0,
                    frozen=True,
                )
        return neuron_id

    def _ensure_path(
        self,
        situation_id: str,
        action_id: str,
        context: tuple[str, ...],
        action: str,
    ) -> str:
        path_id = _compound_id("experience:path", situation_id, action)
        if path_id not in self.brain.neurons:
            signature = "\x1f".join(context)
            self.brain.add_neuron(
                path_id,
                labels={
                    "experience",
                    "experience_path",
                    "experience_action:" + action.encode("utf-8").hex(),
                    "experience_context:" + signature.encode("utf-8").hex(),
                },
                memory_capacity=64,
            )
            self.brain.connect(
                situation_id,
                path_id,
                weight=0.35,
                learning_rate=0.0,
                frozen=True,
            )
            self.brain.connect(
                action_id,
                path_id,
                weight=0.28,
                learning_rate=0.0,
                frozen=True,
            )
            self._index_causal_path(self.brain.neurons[path_id])
        return path_id

    def _ensure_outcome(self, outcome: float, done: bool) -> str:
        kind = "success" if outcome > 0.0 else "failure" if outcome < 0.0 else "neutral"
        if done:
            kind += ":terminal"
        neuron_id = f"experience:outcome:{kind}"
        neuron = self.brain.neurons.get(neuron_id)
        if neuron is None:
            neuron = self.brain.add_neuron(
                neuron_id,
                labels={"experience", "experience_outcome", "outcome", kind},
                memory_capacity=48,
            )
        neuron.state.experience_count += 1
        delta = outcome - neuron.state.outcome_mean
        neuron.state.outcome_mean += delta / neuron.state.experience_count
        neuron.state.outcome_m2 += delta * (outcome - neuron.state.outcome_mean)
        neuron.state.last_outcome = outcome
        return neuron_id

    def _update_outcome_connection(
        self, path_id: str, outcome_id: str, outcome: float
    ) -> None:
        key = (path_id, outcome_id)
        connection = self.brain.connections.get(key)
        if connection is None:
            connection = self.brain.connect(
                path_id,
                outcome_id,
                weight=outcome,
                learning_rate=0.0,
                frozen=True,
            )
        else:
            connection.weight = clamp(
                0.82 * connection.weight + 0.18 * outcome, -1.0, 1.0
            )
        path = self.brain.neurons[path_id]
        connection.utility = path.state.experience_confidence

    def _consolidate_paths(self, *, protect: str) -> None:
        paths = [
            neuron
            for neuron in self.brain.neurons.values()
            if "experience_path" in neuron.labels
        ]
        excess = len(paths) - self.config.max_path_neurons
        if excess <= 0:
            return
        removable = [neuron for neuron in paths if neuron.neuron_id != protect]
        removable.sort(
            key=lambda neuron: (
                neuron.state.experience_confidence
                * (0.1 + abs(neuron.state.outcome_mean)),
                neuron.state.experience_count,
                neuron.state.age,
            )
        )
        for path in removable[:excess]:
            action = _label_text(path, "experience_action:")
            if action is not None:
                self._paths_by_action.get(action, set()).discard(path.neuron_id)
                for feature in _path_context(path):
                    self._paths_by_context_feature.get((action, feature), set()).discard(
                        path.neuron_id
                    )
            parent_hex = path.neuron_id.encode("utf-8").hex()
            dependents = [
                neuron_id
                for neuron_id, neuron in self.brain.neurons.items()
                if f"experience_parent:{parent_hex}" in neuron.labels
            ]
            for neuron_id in dependents:
                self.brain.remove_neuron(neuron_id)
            self.brain.remove_neuron(path.neuron_id)


def encode_observation(observation: object, *, limit: int = 1024) -> tuple[str, ...]:
    """Verwandelt eine Wahrnehmung verlustarm in diskrete NVB-Merkmale.

    Auch Array-aehnliche Objekte aus spaeteren Umgebungsadaptern werden ueber
    deren ``tolist``-Sicht gelesen, ohne eine externe Bibliothek zu importieren.
    """

    if limit <= 0:
        raise ValueError("limit muss positiv sein")
    features: list[str] = []

    def visit(value: object, path: str) -> None:
        if len(features) >= limit:
            return
        if isinstance(value, Mapping):
            for key in sorted(value, key=lambda item: str(item)):
                visit(value[key], _join_path(path, str(key)))
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, _join_path(path, str(index)))
            return
        if isinstance(value, (set, frozenset)):
            for index, item in enumerate(sorted(value, key=lambda item: repr(item))):
                visit(item, _join_path(path, str(index)))
            return
        to_list = getattr(value, "tolist", None)
        if callable(to_list) and not isinstance(value, (str, bytes, bytearray)):
            converted = to_list()
            if converted is not value:
                visit(converted, path)
                return
        features.append(f"{path or 'value'}={_scalar_text(value)}")

    visit(observation, "")
    if len(features) >= limit:
        features[-1] = f"observation=truncated-at-{limit}"
    return tuple(sorted(set(features)))


def _clean_actions(actions: Sequence[str]) -> tuple[str, ...]:
    cleaned = tuple(dict.fromkeys(str(action).strip() for action in actions if str(action).strip()))
    if not cleaned:
        raise ValueError("Mindestens eine moegliche Handlung wird benoetigt")
    return cleaned


def _deliberation_focus(context: tuple[str, ...], limit: int = 8) -> tuple[str, ...]:
    """Verdichtet eine Wahrnehmung zu einem kleinen momentanen Arbeitsfokus."""

    priorities = (
        "action-feedback.",
        "action-cues.",
        "possibilities.",
        "prospects.",
        "object-relations.",
        "orientation.",
        "mission.",
        "request.",
        "task.",
        "carrying",
    )

    def rank(feature: str) -> tuple[int, int, str]:
        try:
            priority = next(
                index for index, prefix in enumerate(priorities)
                if feature.startswith(prefix)
            )
        except StopIteration:
            priority = len(priorities)
        # Rohe Raster-/Bildwerte bleiben Wahrnehmung, dominieren aber nicht
        # den kleinen berichtbaren Arbeitsfokus.
        raw_penalty = 1 if feature.startswith(("view.", "image.")) else 0
        return raw_penalty, priority, feature

    return tuple(sorted(context, key=rank)[:limit])


def _deliberation_reasons(
    candidates: tuple[DeliberationCandidate, ...],
    margin: float,
    explore: bool,
) -> tuple[str, ...]:
    winner = candidates[0]
    reasons: list[str] = []
    if winner.expected_outcome > 0.05:
        reasons.append("positive-erwartung")
    elif winner.expected_outcome < -0.05:
        reasons.append("geringstes-erwartetes-risiko")
    else:
        reasons.append("offene-folge")
    if winner.prospective_value > 0.05:
        reasons.append("guenstige-folgehandlung")
    if winner.route_value > 0.05:
        reasons.append("erinnerter-erfolgsweg")
    if winner.suppressed_route_value > 0.01:
        reasons.append("unmittelbares-risiko-beachtet")
    elif any(candidate.suppressed_route_value > 0.01 for candidate in candidates[1:]):
        reasons.append("riskante-route-verworfen")
    if winner.immediate_risk_cost > 0.01:
        reasons.append("unvermeidbares-rest-risiko")
    elif any(candidate.immediate_risk_cost > 0.01 for candidate in candidates[1:]):
        reasons.append("unmittelbarer-schaden-vermieden")
    if explore and winner.information_gain > 0.01:
        reasons.append("erkenntnisgewinn")
    if any(candidate.loop_cost > 0.0 for candidate in candidates[1:]):
        reasons.append("schleife-vermieden")
    reasons.append(
        "klarer-vorsprung" if margin >= 0.15 else "entscheidungskonflikt"
    )
    return tuple(reasons)


def _apply_immediate_risk_gate(
    expected_outcome: float,
    confidence: float,
    route_value: float,
) -> tuple[float, float]:
    """Begrenzt Erinnerungen, wenn aktuelle Erfahrung eine Gefahr vorhersagt.

    Eine erfolgreiche Langzeitroute ist nur ein Hinweis, keine Erlaubnis, eine
    unmittelbar negativ erwartete Folge zu ignorieren. Die Begrenzung ist
    absichtlich domänenneutral: Sie gilt ebenso für Bewegungen, Werkzeuge oder
    sprachliche Handlungen. Je sicherer und negativer die lokale Vorhersage,
    desto weniger darf ein positiver Routenwert sie überstimmen.
    """

    if route_value <= 0.0 or expected_outcome >= 0.0:
        return route_value, 0.0
    learned_risk = clamp(-expected_outcome * (0.35 + 0.65 * confidence), 0.0, 1.0)
    # Bereits ein schwaches, aber gelerntes negatives Signal muss den enormen
    # Hebel einer alten Erfolgsroute begrenzen. Bei wachsender Evidenz wird die
    # Route vollständig ausgeblendet.
    retained_fraction = clamp(1.0 - learned_risk / 0.025, 0.0, 1.0)
    gated = route_value * retained_fraction
    return gated, route_value - gated


def _immediate_risk_cost(
    expected_outcome: float,
    confidence: float,
    scale: float,
) -> float:
    """Macht einen gelernten unmittelbaren Schaden entscheidungswirksam.

    Ein kleiner Mittelwert kann aus vielen neutralen und wenigen katastrophalen
    Folgen entstehen. Ohne diese nichtlineare Gewichtung wuerde eine alte
    Schleifen- oder Routenbewertung den bekannten Schaden dennoch ueberstimmen.
    """

    if expected_outcome >= 0.0:
        return 0.0
    return -expected_outcome * (0.35 + 0.65 * confidence) * max(0.0, scale)


def _causal_features(context: tuple[str, ...], action: str) -> tuple[str, ...]:
    """Kleine, ortsunabhaengige Merkmalsmenge fuer Handlungsmoeglichkeiten."""

    generic_prefix = f"action-cues.{_escaped_path_part(action)}."
    generic = tuple(
        sorted(feature for feature in context if feature.startswith(generic_prefix))
    )
    if generic:
        # Einzelmerkmale reichen fuer neue Situationen nicht immer aus: Das
        # gleiche Merkmal kann in mehreren gegensaetzlichen Bedingungen
        # vorkommen. Kleine Paar-Neuronen lernen deshalb Zusammenhaenge wie
        # "Schreibhandlung + angefordertes Wort vorhanden" oder
        # "Interaktion + physische Gelegenheit vorhanden", ohne deren
        # Bedeutung im Agenten fest zu codieren.
        conjunctions = tuple(
            _causal_conjunction(left, right)
            for index, left in enumerate(generic)
            for right in generic[index + 1 :]
        )
        return generic + conjunctions

    # Kompatibilitaet fuer NVB-Dateien aus der Zeit vor der allgemeinen
    # action-cues-Schnittstelle.
    front_prefixes = ("possibilities.front=", "view.3.5=")
    if action == "left":
        prefixes = front_prefixes + (
            "possibilities.left-after-turn=", "view.2.6="
        )
    elif action == "right":
        prefixes = front_prefixes + (
            "possibilities.right-after-turn=", "view.4.6="
        )
    elif action in {"pickup", "toggle"}:
        prefixes = front_prefixes + ("carrying=", "carrying.type=", "carrying.color=")
    elif action == "drop":
        prefixes = ("carrying=", "carrying.type=", "carrying.color=")
    else:
        prefixes = front_prefixes
    return tuple(
        sorted(
            feature
            for feature in context
            if any(feature.startswith(prefix) for prefix in prefixes)
        )
    )


def _shared_causal_features(
    context: tuple[str, ...], action: str
) -> tuple[str, ...]:
    """Entfernt Aktionsnamen, bewahrt aber Rollen und Bedingungen.

    So kann eine an einem Kandidaten gelernte Beziehung auf einen anderen
    Kandidaten oder später auf eine andere Werkzeughandlung übertragen werden.
    Der Inhalt der Bedingung bleibt vollständig vom Umgebungsadapter bestimmt;
    der Agent kennt weder Textwelt-Eigenschaften noch MiniGrid-Objekte.
    """

    prefix = f"action-cues.{_escaped_path_part(action)}."
    normalized = tuple(
        sorted(
            "action-cue." + feature[len(prefix) :]
            for feature in context
            if feature.startswith(prefix)
        )
    )
    if not normalized:
        return ()
    conjunctions = tuple(
        _causal_conjunction(left, right)
        for index, left in enumerate(normalized)
        for right in normalized[index + 1 :]
    )
    # Einzelbedingungen wie ``applicability=possible`` sind zwischen sehr
    # verschiedenen Handlungen zu allgemein. Geteilt werden deshalb nur
    # Rollenbeziehungen; bei genau einer vorhandenen Bedingung bleibt diese
    # als vorsichtiger Kompatibilitätsfall erhalten.
    return conjunctions if conjunctions else normalized


def _causal_conjunction(left: str, right: str) -> str:
    first, second = sorted((left, right))
    return "action-relation:" + first.encode("utf-8").hex() + ":" + second.encode(
        "utf-8"
    ).hex()


def _simulate_local_action(
    context: tuple[str, ...], action: str
) -> tuple[str, ...]:
    """Wendet einen vom Umgebungsadapter gelieferten inneren Probezug an."""

    generic_prefix = f"prospects.{_escaped_path_part(action)}."
    prospective = tuple(
        feature for feature in context if feature.startswith(generic_prefix)
    )
    if prospective:
        replacements = {
            "possibilities." + feature[len(generic_prefix) :].split("=", 1)[0]:
            feature.split("=", 1)[1]
            for feature in prospective
            if "=" in feature
        }
        simulated = [
            feature
            for feature in context
            if not any(
                feature.startswith(prefix + "=") for prefix in replacements
            )
            and not feature.startswith("action-feedback.")
        ]
        simulated.extend(
            f"{prefix}={value}" for prefix, value in replacements.items()
        )
        simulated.extend(
            (
                f"action-feedback.action={action}",
                "action-feedback.effect=simulated",
            )
        )
        return tuple(sorted(set(simulated)))

    # Alte MiniGrid-Zustaende besassen noch keine generischen Prospekte.
    if action not in {"left", "right"}:
        return context
    side_prefixes = (
        ("possibilities.left-after-turn=", "view.2.6=")
        if action == "left"
        else ("possibilities.right-after-turn=", "view.4.6=")
    )
    side_value = None
    for feature in context:
        if feature.startswith(side_prefixes[0]):
            side_value = feature[len(side_prefixes[0]) :]
            break
        if feature.startswith(side_prefixes[1]):
            side_value = feature[len(side_prefixes[1]) :]
    if side_value is None:
        return context
    simulated = [
        feature
        for feature in context
        if not feature.startswith(
            (
                "possibilities.front=", "view.3.5=",
                "orientation.last-action=", "orientation.last-effect=",
            )
        )
    ]
    simulated.extend(
        (
            f"possibilities.front={side_value}",
            f"view.3.5={side_value}",
            f"orientation.last-action={action}",
            "orientation.last-effect=turned",
        )
    )
    return tuple(sorted(set(simulated)))


def _escaped_path_part(value: str) -> str:
    return value.replace("\\", "\\\\").replace(".", "\\.")


def _scalar_text(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nonfinite"
        return format(value, ".12g")
    if isinstance(value, bytes):
        return "bytes:" + value.hex()
    return str(value).replace("\\", "\\\\").replace("\n", "\\n")


def _join_path(prefix: str, part: str) -> str:
    escaped = part.replace("\\", "\\\\").replace(".", "\\.")
    return f"{prefix}.{escaped}" if prefix else escaped


def _bounded_outcome(value: float) -> float:
    return value / (1.0 + abs(value))


def _overlap(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _fnv1a64(text: str) -> int:
    value = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def _text_id(prefix: str, text: str) -> str:
    return f"{prefix}:{_fnv1a64(text):016x}"


def _compound_id(prefix: str, first: str, second: str) -> str:
    return _text_id(prefix, first + "\x1e" + second)


def _label_text(neuron: VirtualNeuron, prefix: str) -> str | None:
    label = next((value for value in neuron.labels if value.startswith(prefix)), None)
    if label is None:
        return None
    try:
        return bytes.fromhex(label[len(prefix) :]).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def _path_context(neuron: VirtualNeuron) -> tuple[str, ...]:
    signature = _label_text(neuron, "experience_context:")
    return tuple(signature.split("\x1f")) if signature else ()


def _route_context(neuron: VirtualNeuron) -> tuple[str, ...]:
    signature = _label_text(neuron, "experience_route_context:")
    return tuple(signature.split("\x1f")) if signature else ()


def _route_features(context: tuple[str, ...]) -> tuple[str, ...]:
    """Stabile, auf andere Welten uebertragbare Merkmale eines Wegmoments."""

    relations = tuple(
        feature for feature in context if feature.startswith("object-relations.")
    )
    if not relations:
        # Die Wegverdichtung ist eine raeumliche Spezialisierung des
        # allgemeinen Erfahrungslernens. Sprach- und sonstige Aufgaben ohne
        # beobachtete Objektlage duerfen dadurch nicht umgelenkt werden.
        return ()
    prefixes = (
        "object-relations.",
        "mission.",
        "carrying=",
        "carrying.type=",
        "carrying.color=",
        "possibilities.",
        "action-cues.",
    )
    return tuple(
        sorted(feature for feature in context if feature.startswith(prefixes))
    )


def _route_state_signature(context: tuple[str, ...]) -> tuple[str, ...]:
    """Episodische Identitaet zum Erkennen selbst erzeugter Schleifen."""

    positional_prefixes = (
        "orientation.relative-x=",
        "orientation.relative-y=",
        "orientation.heading=",
    )
    return tuple(
        sorted(
            set(_route_features(context))
            | {
                feature
                for feature in context
                if feature.startswith(positional_prefixes)
            }
        )
    )
