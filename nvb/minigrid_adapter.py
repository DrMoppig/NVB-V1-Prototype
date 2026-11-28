"""Optionale Bruecke zwischen MiniGrid und dem eigenen NVB-Erfahrungszyklus.

MiniGrid liefert nur die Aussenwelt. Die Bruecke uebersetzt deren lokales
Sichtfeld in NVB-Wahrnehmungsmerkmale und fuehrt benannte NVB-Handlungen aus.
Sie enthaelt selbst keinen Lernalgorithmus.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .experience import ExperienceOutcome
from .language import tokenize


_FALLBACK_OBJECTS = {
    0: "unseen",
    1: "empty",
    2: "wall",
    3: "floor",
    4: "door",
    5: "key",
    6: "ball",
    7: "box",
    8: "goal",
    9: "lava",
    10: "agent",
}
_FALLBACK_COLORS = {
    0: "red",
    1: "green",
    2: "blue",
    3: "purple",
    4: "yellow",
    5: "grey",
}
_FALLBACK_STATES = {0: "open", 1: "closed", 2: "locked"}
_DIRECTIONS = {0: "east", 1: "south", 2: "west", 3: "north"}
_DIRECTION_VECTORS = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}

# Eigene NVB-Lehrwelten kombinieren keine Loesungslogik mit dem Agenten. Sie
# vereinfachen ausschliesslich eine bestehende MiniGrid-Welt, damit genau eine
# neue Faehigkeit ein beobachtbares Erfolgssignal erhalten kann.
_NVB_ENVIRONMENT_VARIANTS: dict[
    str, tuple[str, dict[str, object], str | None, str | None]
] = {
    "NVB-MiniGrid-Wall-Blocked-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "wall-ahead",
        "experience-blocked",
    ),
    "NVB-MiniGrid-Wall-Turn-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "wall-ahead",
        "turn-away",
    ),
    "NVB-MiniGrid-Obstacle-Blocked-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "obstacle-ahead",
        "experience-blocked",
    ),
    "NVB-MiniGrid-Obstacle-Turn-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "obstacle-ahead",
        "turn-away",
    ),
    "NVB-MiniGrid-Obstacle-Avoid-5x5-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "obstacle-ahead",
        None,
    ),
    "NVB-MiniGrid-Door-Blocked-Guided-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "door-ahead-no-key",
        "experience-blocked",
    ),
    "NVB-MiniGrid-Lava-Blocked-Guided-v0": (
        "MiniGrid-LavaGapS5-v0",
        {},
        "lava-ahead",
        "experience-hazard",
    ),
    "NVB-MiniGrid-Lava-Turn-Guided-v0": (
        "MiniGrid-LavaGapS5-v0",
        {},
        "lava-ahead",
        "turn-away",
    ),
    "NVB-MiniGrid-Lava-Avoid-5x5-v0": (
        "MiniGrid-LavaGapS5-v0",
        {},
        "lava-ahead",
        None,
    ),
    "NVB-MiniGrid-Pickup-Empty-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "empty-ahead",
        "experience-ineffective",
    ),
    "NVB-MiniGrid-Toggle-Empty-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "empty-ahead",
        "experience-ineffective",
    ),
    "NVB-MiniGrid-Drop-Empty-Guided-v0": (
        "MiniGrid-Empty-Random-5x5-v0",
        {},
        "empty-ahead",
        "experience-ineffective",
    ),
    "NVB-MiniGrid-Pickup-Ahead-Guided-5x5-v0": (
        "MiniGrid-Fetch-5x5-N2-v0",
        {"numObjs": 1},
        "pickup-ahead",
        None,
    ),
    "NVB-MiniGrid-Pickup-Ahead-5x5-v0": (
        "MiniGrid-Fetch-5x5-N2-v0",
        {"numObjs": 1},
        "pickup-ahead",
        None,
    ),
    "NVB-MiniGrid-Pickup-One-5x5-v0": (
        "MiniGrid-Fetch-5x5-N2-v0",
        {"numObjs": 1},
        None,
        None,
    ),
    "NVB-MiniGrid-Unlock-Ahead-Guided-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "unlock-ahead",
        None,
    ),
    "NVB-MiniGrid-Unlock-Ahead-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "unlock-ahead",
        None,
    ),
    "NVB-MiniGrid-Key-Pickup-Ahead-Guided-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-ahead",
        "carry-key",
    ),
    "NVB-MiniGrid-Key-Pickup-Ahead-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-ahead",
        "carry-key",
    ),
    "NVB-MiniGrid-Carry-Key-Then-Unlock-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-carried-short-door",
        None,
    ),
    "NVB-MiniGrid-Carry-Key-Then-Unlock-Guided-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-carried-short-door",
        None,
    ),
    "NVB-MiniGrid-Key-Ahead-Then-Unlock-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-path-door",
        None,
    ),
    "NVB-MiniGrid-Key-Ahead-Then-Unlock-Guided-v0": (
        "MiniGrid-Unlock-v0",
        {},
        "key-path-door",
        None,
    ),
}


class MiniGridUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class MiniGridStepInfo:
    terminated: bool
    truncated: bool
    raw_info: Mapping[str, Any]


class SpatialOrientation:
    """Episodischer Eigenkompass ohne Wissen ueber Ziel- oder Objektpositionen."""

    def __init__(self) -> None:
        self.origin: tuple[int, int] | None = None
        self.position: tuple[int, int] | None = None
        self.direction: int | None = None
        self.visits: dict[tuple[int, int], int] = {}
        self.last_action = "none"
        self.last_effect = "start"

    def reset(self, base: object) -> None:
        position = self._read_position(base)
        self.origin = position
        self.position = position
        self.direction = self._read_direction(base)
        self.visits = {position: 1} if position is not None else {}
        self.last_action = "none"
        self.last_effect = "start"

    def update(
        self,
        base: object,
        action: str,
        previous_position: tuple[int, int] | None,
        previous_direction: int | None,
        interaction_effect: str | None = None,
    ) -> None:
        position = self._read_position(base)
        direction = self._read_direction(base)
        if position is not None:
            self.visits[position] = self.visits.get(position, 0) + 1
        if interaction_effect is not None:
            effect = interaction_effect
        elif previous_position is not None and position != previous_position:
            effect = "moved"
        elif previous_direction is not None and direction != previous_direction:
            effect = "turned"
        else:
            effect = "blocked-or-unchanged"
        self.position = position
        self.direction = direction
        self.last_action = action
        self.last_effect = effect

    def signals(self) -> dict[str, object]:
        if self.origin is None or self.position is None:
            return {"available": False}
        relative_x = self.position[0] - self.origin[0]
        relative_y = self.position[1] - self.origin[1]
        visits_here = self.visits.get(self.position, 0)
        return {
            "available": True,
            "relative-x": relative_x,
            "relative-y": relative_y,
            "distance-from-start": abs(relative_x) + abs(relative_y),
            "heading": _DIRECTIONS.get(
                self.direction, "unknown" if self.direction is None else str(self.direction)
            ),
            "visits-here": "first" if visits_here <= 1 else "revisited",
            "known-positions": len(self.visits),
            "last-action": self.last_action,
            "last-effect": self.last_effect,
        }

    @staticmethod
    def _read_position(base: object) -> tuple[int, int] | None:
        raw = getattr(base, "agent_pos", None)
        if raw is None:
            return None
        try:
            return int(raw[0]), int(raw[1])
        except (TypeError, ValueError, IndexError):
            return None

    @staticmethod
    def _read_direction(base: object) -> int | None:
        raw = getattr(base, "agent_dir", None)
        try:
            return int(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None


class MiniGridAdapter:
    """Passt eine bereits erzeugte Gymnasium-MiniGrid-Umgebung an NVB an."""

    def __init__(
        self,
        environment: object,
        *,
        seed: int | None = 7,
        living_cost: float = 0.0,
        actions: Sequence[str] | None = None,
        render_delay: float = 0.0,
        vary_seed: bool = False,
        teaching_setup: str | None = None,
        lesson_goal: str | None = None,
    ) -> None:
        self.environment = environment
        self.seed = seed
        self.living_cost = float(living_cost)
        if render_delay < 0.0:
            raise ValueError("render_delay darf nicht negativ sein")
        self.render_delay = float(render_delay)
        self.vary_seed = bool(vary_seed)
        self.teaching_setup = teaching_setup
        self.lesson_goal = lesson_goal
        self._episode_index = 0
        self._last_observation: object | None = None
        self._previous_view: tuple[tuple[str, ...], ...] | None = None
        self._last_action_feedback: dict[str, object] = {
            "action": "none",
            "effect": "none",
            "changed": False,
        }
        self.orientation = SpatialOrientation()
        all_actions = self._read_actions()
        if actions is None:
            self._actions = all_actions
        else:
            requested = tuple(dict.fromkeys(str(action) for action in actions))
            unknown = set(requested) - all_actions.keys()
            if unknown:
                raise ValueError(
                    f"MiniGrid kennt diese Handlungen nicht: {sorted(unknown)}"
                )
            self._actions = {name: all_actions[name] for name in requested}
        self._object_names, self._color_names, self._state_names = _minigrid_names()

    def reset(self) -> object:
        reset = getattr(self.environment, "reset", None)
        if not callable(reset):
            raise TypeError("MiniGrid-Umgebung besitzt keine reset-Methode")
        current_seed = self.seed
        if current_seed is not None and self.vary_seed:
            current_seed += self._episode_index
        result = reset(seed=current_seed) if current_seed is not None else reset()
        self._episode_index += 1
        observation = result[0] if isinstance(result, tuple) else result
        if self.teaching_setup == "pickup-ahead":
            observation = self._place_pickup_object_ahead(observation)
        elif self.teaching_setup == "wall-ahead":
            observation = self._place_agent_facing_type(observation, "wall")
        elif self.teaching_setup == "wall-random":
            observation = self._place_agent_facing_type(observation, "wall")
        elif self.teaching_setup == "obstacle-ahead":
            observation = self._place_static_obstacle_ahead(observation)
        elif self.teaching_setup == "obstacle-random":
            observation = self._place_static_obstacle_random(observation)
        elif self.teaching_setup == "door-ahead-no-key":
            observation = self._place_agent_facing_type(observation, "door")
        elif self.teaching_setup == "lava-ahead":
            observation = self._place_agent_facing_type(observation, "lava")
        elif self.teaching_setup == "empty-ahead":
            observation = self._place_empty_ahead(observation)
        elif self.teaching_setup == "unlock-ahead":
            observation = self._place_locked_door_ahead_with_key(observation)
        elif self.teaching_setup == "key-ahead":
            observation = self._place_matching_key_ahead(observation)
        elif self.teaching_setup == "key-carried-short-door":
            observation = self._place_locked_door_with_key(observation, distance=2)
        elif self.teaching_setup == "key-path-door":
            observation = self._place_key_on_short_path_to_door(observation)
        base = getattr(self.environment, "unwrapped", self.environment)
        self.orientation.reset(base)
        self._last_action_feedback = {
            "action": "none",
            "effect": "none",
            "changed": False,
        }
        self._previous_view = None
        self._last_observation = self._translate(observation)
        self._pause()
        return self._last_observation

    def available_actions(self) -> Sequence[str]:
        return tuple(self._actions)

    def action_codes(self) -> dict[str, int]:
        """Liefert eine Kopie fuer getrennte Evaluatoren, nie als Beobachtung."""

        return dict(self._actions)

    def act(self, action: str) -> ExperienceOutcome:
        if action not in self._actions:
            raise ValueError(f"Unbekannte MiniGrid-Handlung: {action}")
        step = getattr(self.environment, "step", None)
        if not callable(step):
            raise TypeError("MiniGrid-Umgebung besitzt keine step-Methode")
        base = getattr(self.environment, "unwrapped", self.environment)
        carrying_before = getattr(base, "carrying", None)
        interaction_before = self._interaction_snapshot(base)
        previous_position = self.orientation.position
        previous_direction = self.orientation.direction
        result = step(self._actions[action])
        if not isinstance(result, tuple) or len(result) not in (4, 5):
            raise TypeError("Unerwartetes MiniGrid-Schrittergebnis")
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
        else:
            observation, reward, done, info = result
            terminated, truncated = bool(done), False
        carrying_after = getattr(base, "carrying", None)
        interaction_after = self._interaction_snapshot(base)
        interaction_effect = None
        if action in {"pickup", "drop", "toggle"}:
            interaction_effect = (
                "interaction-succeeded"
                if interaction_after != interaction_before
                else "interaction-failed"
            )
        lesson_reason = ""
        lesson_completed = (
            self.lesson_goal == "carry-key"
            and carrying_before is None
            and getattr(carrying_after, "type", None) == "key"
        )
        if lesson_completed:
            reward, terminated, truncated = 1.0, True, False
            lesson_reason = "carry-key"
        position_after = SpatialOrientation._read_position(base)
        direction_after = SpatialOrientation._read_direction(base)
        if (
            self.lesson_goal == "experience-blocked"
            and action == "forward"
            and position_after == previous_position
        ):
            reward, terminated, truncated = -1.0, True, False
            lesson_reason = "blocked"
        elif self.lesson_goal == "experience-hazard" and action == "forward":
            reward, terminated, truncated = -1.0, True, False
            lesson_reason = "hazard"
        elif (
            self.lesson_goal == "experience-ineffective"
            and interaction_effect == "interaction-failed"
        ):
            reward, terminated, truncated = -1.0, True, False
            lesson_reason = "ineffective-interaction"
        elif (
            self.lesson_goal == "turn-away"
            and action in {"left", "right"}
            and direction_after != previous_direction
        ):
            new_front = self._front_object(base)
            can_overlap = getattr(new_front, "can_overlap", None)
            clear_ahead = new_front is None or (
                callable(can_overlap) and bool(can_overlap())
            )
            reward = 1.0 if clear_ahead else -1.0
            terminated, truncated = True, False
            lesson_reason = (
                "turned-away" if clear_ahead else "turned-toward-blockage"
            )
        self.orientation.update(
            base,
            action,
            previous_position,
            previous_direction,
            interaction_effect,
        )
        observed_effect = self.orientation.last_effect
        action_changed_world = observed_effect in {
            "moved",
            "turned",
            "interaction-succeeded",
        }
        self._last_action_feedback = {
            "action": action,
            "effect": (
                "succeeded"
                if action_changed_world
                else "failed"
                if observed_effect in {"interaction-failed", "blocked-or-unchanged"}
                else "neutral"
            ),
            "changed": action_changed_world,
            "observed-effect": observed_effect,
        }
        done = bool(terminated or truncated)
        shaped_reward = float(reward)
        if not done:
            shaped_reward += self.living_cost
        self._last_observation = self._translate(observation)
        self._pause()
        reason = "terminated" if terminated else "truncated" if truncated else "running"
        if lesson_reason:
            reason += f":lesson-completed:{lesson_reason}"
        if info:
            reason += ":" + ",".join(sorted(str(key) for key in info))
        return ExperienceOutcome(
            self._last_observation,
            shaped_reward,
            done,
            reason,
        )

    def close(self) -> None:
        close = getattr(self.environment, "close", None)
        if callable(close):
            close()

    def _pause(self) -> None:
        if self.render_delay > 0.0:
            time.sleep(self.render_delay)

    def _place_pickup_object_ahead(self, fallback: object) -> object:
        """Stellt nur die isolierte Motoriklektion her, ohne eine Aktion auszufuehren."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        if grid is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        for target_x in range(width):
            for target_y in range(height):
                target = grid.get(target_x, target_y)
                can_pickup = getattr(target, "can_pickup", None)
                if target is None or not callable(can_pickup) or not can_pickup():
                    continue
                for direction, (dx, dy) in enumerate(directions):
                    agent_x, agent_y = target_x - dx, target_y - dy
                    if not (0 <= agent_x < width and 0 <= agent_y < height):
                        continue
                    if grid.get(agent_x, agent_y) is not None:
                        continue
                    base.agent_pos = (agent_x, agent_y)
                    base.agent_dir = direction
                    observation = base.gen_obs()
                    render = getattr(self.environment, "render", None)
                    if callable(render) and getattr(base, "render_mode", None) == "human":
                        render()
                    return observation
        return fallback

    def _place_agent_facing_type(self, fallback: object, object_type: str) -> object:
        """Positioniert das NVB vor einem vorhandenen Hindernistyp."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        if grid is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        candidates: list[tuple[int, int, int]] = []
        for target_x in range(width):
            for target_y in range(height):
                target = grid.get(target_x, target_y)
                if getattr(target, "type", None) != object_type:
                    continue
                for direction, (dx, dy) in enumerate(directions):
                    agent_x, agent_y = target_x - dx, target_y - dy
                    if not (0 <= agent_x < width and 0 <= agent_y < height):
                        continue
                    if grid.get(agent_x, agent_y) is not None:
                        continue
                    candidates.append((agent_x, agent_y, direction))
        if candidates:
            random_source = getattr(base, "np_random", None)
            integers = getattr(random_source, "integers", None)
            index = int(integers(len(candidates))) if callable(integers) else 0
            agent_x, agent_y, direction = candidates[index]
            base.agent_pos = (agent_x, agent_y)
            base.agent_dir = direction
            if object_type == "door":
                base.carrying = None
            return self._regenerate_observation(base)
        return fallback

    def _place_static_obstacle_ahead(self, fallback: object) -> object:
        """Setzt ein neutrales, nicht durchquerbares Objekt direkt voraus."""

        try:
            from minigrid.core.world_object import Ball  # type: ignore[import-not-found]
        except ImportError:
            return fallback
        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        if grid is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        candidates: list[tuple[int, int, int, int, int]] = []
        for agent_x in range(1, max(1, width - 1)):
            for agent_y in range(1, max(1, height - 1)):
                if grid.get(agent_x, agent_y) is not None:
                    continue
                for direction, (dx, dy) in enumerate(directions):
                    target_x, target_y = agent_x + dx, agent_y + dy
                    if not (0 <= target_x < width and 0 <= target_y < height):
                        continue
                    if grid.get(target_x, target_y) is not None:
                        continue
                    candidates.append(
                        (agent_x, agent_y, direction, target_x, target_y)
                    )
        if candidates:
            random_source = getattr(base, "np_random", None)
            integers = getattr(random_source, "integers", None)
            index = int(integers(len(candidates))) if callable(integers) else 0
            agent_x, agent_y, direction, target_x, target_y = candidates[index]
            grid.set(target_x, target_y, Ball("blue"))
            base.agent_pos = (agent_x, agent_y)
            base.agent_dir = direction
            return self._regenerate_observation(base)
        return fallback

    def _place_static_obstacle_random(self, fallback: object) -> object:
        """Erhaelt das Hindernis, entfernt aber die vorgegebene Startsituation."""

        try:
            from minigrid.core.world_object import Ball  # type: ignore[import-not-found]
        except ImportError:
            return fallback
        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        if grid is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        agent_position = SpatialOrientation._read_position(base)
        candidates = [
            (x, y)
            for x in range(1, max(1, width - 1))
            for y in range(1, max(1, height - 1))
            if (x, y) != agent_position and grid.get(x, y) is None
        ]
        if not candidates:
            return fallback
        random_source = getattr(base, "np_random", None)
        integers = getattr(random_source, "integers", None)
        index = int(integers(len(candidates))) if callable(integers) else 0
        target_x, target_y = candidates[index]
        grid.set(target_x, target_y, Ball("blue"))
        return self._regenerate_observation(base)

    def _place_empty_ahead(self, fallback: object) -> object:
        """Stellt ein leeres Nachbarfeld fuer wirkungslose Aktionen bereit."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        if grid is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        for agent_x in range(1, max(1, width - 1)):
            for agent_y in range(1, max(1, height - 1)):
                if grid.get(agent_x, agent_y) is not None:
                    continue
                for direction, (dx, dy) in enumerate(directions):
                    if grid.get(agent_x + dx, agent_y + dy) is not None:
                        continue
                    base.agent_pos = (agent_x, agent_y)
                    base.agent_dir = direction
                    base.carrying = None
                    return self._regenerate_observation(base)
        return fallback

    @staticmethod
    def _interaction_snapshot(base: object) -> tuple[object, ...]:
        """Liest nur Eigenzustand und das direkt betroffene Vorderfeld."""

        carrying = getattr(base, "carrying", None)
        carrying_signature = (
            getattr(carrying, "type", None), getattr(carrying, "color", None)
        )
        position = SpatialOrientation._read_position(base)
        direction = SpatialOrientation._read_direction(base)
        grid = getattr(base, "grid", None)
        front_signature: tuple[object, ...] = (None,)
        if position is not None and direction is not None and grid is not None:
            dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[direction % 4]
            front = grid.get(position[0] + dx, position[1] + dy)
            front_signature = (
                getattr(front, "type", None),
                getattr(front, "color", None),
                getattr(front, "is_open", None),
                getattr(front, "is_locked", None),
            )
        return carrying_signature + front_signature

    def _place_locked_door_ahead_with_key(self, fallback: object) -> object:
        """Isoliert die gelernte Wirkung von `toggle` bei getragenem Schluessel."""

        return self._place_locked_door_with_key(fallback, distance=1)

    def _place_matching_key_ahead(self, fallback: object) -> object:
        """Stellt den zur Tuer passenden Schluessel direkt vor das NVB."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        door = getattr(base, "door", None)
        if grid is None or door is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        for target_x in range(width):
            for target_y in range(height):
                target = grid.get(target_x, target_y)
                if getattr(target, "type", None) != "key" or getattr(
                    target, "color", None
                ) != getattr(door, "color", None):
                    continue
                for direction, (dx, dy) in enumerate(directions):
                    agent_x, agent_y = target_x - dx, target_y - dy
                    if not (0 <= agent_x < width and 0 <= agent_y < height):
                        continue
                    if grid.get(agent_x, agent_y) is not None:
                        continue
                    base.agent_pos = (agent_x, agent_y)
                    base.agent_dir = direction
                    return self._regenerate_observation(base)
        return fallback

    def _place_locked_door_with_key(
        self, fallback: object, *, distance: int
    ) -> object:
        """Traegt den passenden Schluessel und stellt die Tuer in kurzer Distanz auf."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        door = getattr(base, "door", None)
        if grid is None or door is None:
            return fallback
        key = None
        key_position: tuple[int, int] | None = None
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        for x in range(width):
            for y in range(height):
                cell = grid.get(x, y)
                if getattr(cell, "type", None) == "key" and getattr(
                    cell, "color", None
                ) == getattr(door, "color", None):
                    key = cell
                    key_position = (x, y)
                    break
            if key is not None:
                break
        door_position_raw = getattr(door, "cur_pos", None)
        if key is None or key_position is None or door_position_raw is None:
            return fallback
        door_x, door_y = int(door_position_raw[0]), int(door_position_raw[1])
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        for direction, (dx, dy) in enumerate(directions):
            agent_x, agent_y = door_x - distance * dx, door_y - distance * dy
            if not (0 <= agent_x < width and 0 <= agent_y < height):
                continue
            path = tuple(
                (door_x - step * dx, door_y - step * dy)
                for step in range(1, distance + 1)
            )
            if any(grid.get(x, y) is not None for x, y in path):
                continue
            grid.set(key_position[0], key_position[1], None)
            base.carrying = key
            key.cur_pos = (-1, -1)
            base.agent_pos = (agent_x, agent_y)
            base.agent_dir = direction
            return self._regenerate_observation(base)
        return fallback

    def _regenerate_observation(self, base: object) -> object:
        observation = base.gen_obs()
        render = getattr(self.environment, "render", None)
        if callable(render) and getattr(base, "render_mode", None) == "human":
            render()
        return observation

    def _place_key_on_short_path_to_door(self, fallback: object) -> object:
        """Erzeugt die kurze, aber nicht vorgegebene Kette pickup-forward-toggle."""

        base = getattr(self.environment, "unwrapped", self.environment)
        grid = getattr(base, "grid", None)
        door = getattr(base, "door", None)
        if grid is None or door is None:
            return fallback
        width = int(getattr(grid, "width", 0))
        height = int(getattr(grid, "height", 0))
        key = None
        old_key_position: tuple[int, int] | None = None
        for x in range(width):
            for y in range(height):
                cell = grid.get(x, y)
                if getattr(cell, "type", None) == "key" and getattr(
                    cell, "color", None
                ) == getattr(door, "color", None):
                    key = cell
                    old_key_position = (x, y)
                    break
            if key is not None:
                break
        door_position_raw = getattr(door, "cur_pos", None)
        if key is None or old_key_position is None or door_position_raw is None:
            return fallback
        door_x, door_y = int(door_position_raw[0]), int(door_position_raw[1])
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
        for direction, (dx, dy) in enumerate(directions):
            key_x, key_y = door_x - dx, door_y - dy
            agent_x, agent_y = door_x - 2 * dx, door_y - 2 * dy
            if not (
                0 <= key_x < width
                and 0 <= key_y < height
                and 0 <= agent_x < width
                and 0 <= agent_y < height
            ):
                continue
            if grid.get(key_x, key_y) is not None or grid.get(agent_x, agent_y) is not None:
                continue
            grid.set(old_key_position[0], old_key_position[1], None)
            grid.set(key_x, key_y, key)
            key.cur_pos = (key_x, key_y)
            base.agent_pos = (agent_x, agent_y)
            base.agent_dir = direction
            observation = base.gen_obs()
            render = getattr(self.environment, "render", None)
            if callable(render) and getattr(base, "render_mode", None) == "human":
                render()
            return observation
        return fallback

    def _read_actions(self) -> dict[str, int]:
        base = getattr(self.environment, "unwrapped", self.environment)
        actions = getattr(base, "actions", None)
        if actions is not None:
            members = getattr(actions, "__members__", None)
            if members:
                return {
                    str(name): int(getattr(member, "value", member))
                    for name, member in members.items()
                }
            try:
                return {
                    str(member.name): int(member.value)
                    for member in actions
                }
            except TypeError:
                pass
        action_space = getattr(self.environment, "action_space", None)
        count = getattr(action_space, "n", None)
        if isinstance(count, int) and count > 0:
            return {f"action-{index}": index for index in range(count)}
        raise TypeError("MiniGrid-Aktionen konnten nicht gelesen werden")

    def _translate(self, observation: object) -> dict[str, object]:
        if not isinstance(observation, Mapping):
            return {"sensor": observation}
        translated: dict[str, object] = {}
        image = observation.get("image")
        if image is not None:
            to_list = getattr(image, "tolist", None)
            grid = to_list() if callable(to_list) else image
            translated_view = self._translate_grid(grid)
            translated["view"] = translated_view
            translated["possibilities"] = self._local_possibilities(translated_view)
            translated["object-relations"] = self._object_relations(translated_view)
            translated["temporal-view"] = self._temporal_view_changes(
                self._previous_view, translated_view
            )
            self._previous_view = translated_view
        direction = observation.get("direction")
        if direction is not None:
            translated["direction"] = _DIRECTIONS.get(int(direction), str(direction))
        mission = observation.get("mission")
        if mission:
            translated["mission"] = tuple(tokenize(str(mission)))
        for key, value in observation.items():
            if key not in {"image", "direction", "mission"}:
                translated[f"extra-{key}"] = value
        base = getattr(self.environment, "unwrapped", self.environment)
        carrying = getattr(base, "carrying", None)
        if carrying is None:
            translated["carrying"] = "nothing"
        else:
            translated["carrying"] = {
                "type": str(getattr(carrying, "type", type(carrying).__name__)),
                "color": str(getattr(carrying, "color", "unknown")),
            }
        possibilities = translated.get("possibilities", {})
        front_object = self._front_object(base)
        translated["action-cues"] = self._action_cues(
            possibilities, carrying, front_object
        )
        translated["prospects"] = self._action_prospects(possibilities)
        translated["action-feedback"] = dict(self._last_action_feedback)
        translated["orientation"] = self.orientation.signals()
        return translated

    def _action_cues(
        self,
        possibilities: object,
        carrying: object | None,
        front_object: object | None,
    ) -> dict[str, dict[str, str]]:
        visible = possibilities if isinstance(possibilities, Mapping) else {}
        front = str(visible.get("front", "unknown"))
        carrying_name = (
            "nothing"
            if carrying is None
            else f"{getattr(carrying, 'color', 'unknown')}-{getattr(carrying, 'type', 'object')}"
        )
        cues: dict[str, dict[str, str]] = {}
        for action in self._actions:
            cue = {
                "front": front,
                "carrying": carrying_name,
                "kind": "other",
                "applicability": "unknown",
            }
            if action == "left":
                cue["kind"] = "turn"
                cue["applicability"] = "possible"
                cue["resulting-front"] = str(
                    visible.get("left-after-turn", "unknown")
                )
            elif action == "right":
                cue["kind"] = "turn"
                cue["applicability"] = "possible"
                cue["resulting-front"] = str(
                    visible.get("right-after-turn", "unknown")
                )
            elif action == "forward":
                cue["kind"] = "movement"
                overlap = getattr(front_object, "can_overlap", None)
                cue["applicability"] = (
                    "possible"
                    if front_object is None or (callable(overlap) and overlap())
                    else "blocked"
                )
            elif action in {"pickup", "drop", "toggle"}:
                cue["kind"] = "interaction"
                if action == "pickup":
                    can_pickup = getattr(front_object, "can_pickup", None)
                    applicable = carrying is None and callable(can_pickup) and can_pickup()
                elif action == "drop":
                    applicable = carrying is not None and front_object is None
                else:
                    # Ob ein Umschalten gelingt, bleibt eine Erfahrung. Der
                    # Adapter meldet nur die sichtbare physische Gelegenheit.
                    applicable = getattr(front_object, "type", None) == "door"
                cue["applicability"] = "possible" if applicable else "absent"
            cues[action] = cue
        return cues

    @staticmethod
    def _front_object(base: object) -> object | None:
        """Liest das direkte Vorderfeld, ohne eine Handlung vorwegzunehmen."""

        position = SpatialOrientation._read_position(base)
        direction = SpatialOrientation._read_direction(base)
        grid = getattr(base, "grid", None)
        get = getattr(grid, "get", None)
        if position is None or direction is None or not callable(get):
            return None
        dx, dy = _DIRECTION_VECTORS.get(direction, (0, 0))
        try:
            return get(position[0] + dx, position[1] + dy)
        except (IndexError, TypeError, ValueError):
            return None

    def _action_prospects(self, possibilities: object) -> dict[str, dict[str, str]]:
        visible = possibilities if isinstance(possibilities, Mapping) else {}
        prospects: dict[str, dict[str, str]] = {}
        if "left" in self._actions:
            prospects["left"] = {
                "front": str(visible.get("left-after-turn", "unknown"))
            }
        if "right" in self._actions:
            prospects["right"] = {
                "front": str(visible.get("right-after-turn", "unknown"))
            }
        return prospects

    @staticmethod
    def _local_possibilities(
        view: tuple[tuple[str, ...], ...]
    ) -> dict[str, str]:
        """Benennt nur sichtbare Nachbarfelder, ohne deren Nutzen vorzugeben.

        MiniGrid liefert das egonzentrische Sichtfeld mit dem Agenten unten in
        der Mitte. Das NVB erhaelt daraus drei rohe Beobachtungen fuer eine
        eigene Vorausberechnung: das Feld voraus sowie die Felder, die nach
        einer Links- oder Rechtsdrehung voraus laegen. Ob beispielsweise eine
        Wand schlecht ist, muss es weiterhin selbst aus Folgen lernen.
        """

        width = len(view)
        height = min((len(column) for column in view), default=0)
        if width < 3 or height < 2:
            return {"available": "false"}
        center_x = width // 2
        agent_y = height - 1

        def cell(x: int, y: int) -> str:
            if 0 <= x < width and 0 <= y < len(view[x]):
                return view[x][y]
            return "outside-view"

        return {
            "available": "true",
            "front": cell(center_x, agent_y - 1),
            "left-after-turn": cell(center_x - 1, agent_y),
            "right-after-turn": cell(center_x + 1, agent_y),
        }

    @staticmethod
    def _object_relations(
        view: tuple[tuple[str, ...], ...]
    ) -> dict[str, str]:
        """Liefert rohe egonzentrische Objektlagen, ohne Nutzen vorzugeben."""

        width = len(view)
        height = min((len(column) for column in view), default=0)
        if width <= 0 or height <= 0:
            return {}
        center_x = width // 2
        agent_y = height - 1
        relations: dict[str, str] = {}
        ignored = {"empty", "unseen", "grey-wall", "wall", "floor"}
        for x, column in enumerate(view):
            for y, cell in enumerate(column[:height]):
                if cell in ignored or cell.endswith("-wall"):
                    continue
                lateral = x - center_x
                forward = agent_y - y
                relations[f"{cell}@{lateral}:{forward}"] = "visible"
        return relations

    @staticmethod
    def _temporal_view_changes(
        previous: tuple[tuple[str, ...], ...] | None,
        current: tuple[tuple[str, ...], ...],
        *,
        limit: int = 48,
    ) -> dict[str, object]:
        """Meldet rohe zeitliche Zellwechsel ohne sie vorzuinterpretieren.

        Das Signal behauptet weder, welches Objekt sich bewegt hat, noch warum
        sich das Sichtfeld änderte. Es gibt dem NVB lediglich die Erfahrung
        ``vorher -> jetzt`` relativ zu seiner momentanen Blickrichtung. Damit
        kann es selbst Zusammenhänge zwischen eigener Aktion, Weltänderung und
        Folge lernen.
        """

        if previous is None:
            return {"available": "false", "changed-count": 0}
        width = min(len(previous), len(current))
        height = min(
            min((len(column) for column in previous[:width]), default=0),
            min((len(column) for column in current[:width]), default=0),
        )
        center_x = width // 2
        agent_y = height - 1
        changes: dict[str, object] = {
            "available": "true",
            "changed-count": 0,
        }
        changed_count = 0
        for x in range(width):
            for y in range(height):
                before = previous[x][y]
                now = current[x][y]
                if before == now:
                    continue
                changed_count += 1
                if len(changes) - 2 >= limit:
                    continue
                lateral = x - center_x
                forward = agent_y - y
                changes[f"cell@{lateral}:{forward}"] = f"{before}->{now}"
        changes["changed-count"] = changed_count
        changes["change"] = "changed" if changed_count else "stable"
        return changes

    def _translate_grid(self, grid: object) -> tuple[tuple[str, ...], ...]:
        rows: list[tuple[str, ...]] = []
        try:
            iterator = iter(grid)  # type: ignore[arg-type]
        except TypeError:
            return ((f"raw:{grid}",),)
        for row in iterator:
            cells: list[str] = []
            for cell in row:
                try:
                    object_index, color_index, state_index = (
                        int(cell[0]),
                        int(cell[1]),
                        int(cell[2]),
                    )
                except (TypeError, ValueError, IndexError):
                    cells.append(f"raw:{cell}")
                    continue
                object_name = self._object_names.get(object_index, f"object-{object_index}")
                if object_name in {"empty", "unseen"}:
                    cells.append(object_name)
                    continue
                color_name = self._color_names.get(color_index, f"color-{color_index}")
                if object_name == "door":
                    state_name = self._state_names.get(state_index, f"state-{state_index}")
                    cells.append(f"{color_name}-{object_name}-{state_name}")
                else:
                    cells.append(f"{color_name}-{object_name}")
            rows.append(tuple(cells))
        return tuple(rows)


def make_minigrid_environment(
    environment_id: str,
    *,
    seed: int | None = 7,
    render: bool = False,
    living_cost: float = 0.0,
    actions: Sequence[str] | None = None,
    render_delay: float = 0.0,
    vary_seed: bool = False,
    assistance: str = "full",
) -> MiniGridAdapter:
    """Erzeugt MiniGrid nur bei ausdruecklichem Aufruf dieses Adapters."""

    try:
        import gymnasium  # type: ignore[import-not-found]
        import minigrid  # noqa: F401  # type: ignore[import-not-found]
    except ImportError as error:
        raise MiniGridUnavailable(
            "MiniGrid fehlt. Installiere die optionale Umgebung mit "
            "'python3 -m pip install minigrid'."
        ) from error
    if assistance not in {"full", "reduced", "none"}:
        raise ValueError("assistance muss full, reduced oder none sein")
    registered_id, variant_options, teaching_setup, lesson_goal = (
        _NVB_ENVIRONMENT_VARIANTS.get(
            environment_id, (environment_id, {}, None, None)
        )
    )
    if assistance == "none":
        # Hilfe bedeutet eine erzwungene, besonders einfache Startsituation.
        # Das relevante Objekt selbst muss im autonomen Transfer erhalten
        # bleiben, sonst wuerde eine andere und leichtere Aufgabe getestet.
        teaching_setup = (
            "obstacle-random"
            if teaching_setup == "obstacle-ahead"
            else "wall-random"
            if teaching_setup == "wall-ahead"
            else None
        )
        lesson_goal = None
    options = dict(variant_options)
    if render:
        options["render_mode"] = "human"
    try:
        environment = gymnasium.make(registered_id, **options)
    except Exception as error:
        raise MiniGridUnavailable(
            f"MiniGrid-Umgebung {environment_id!r} konnte nicht gestartet werden"
        ) from error
    return MiniGridAdapter(
        environment,
        seed=seed,
        living_cost=living_cost,
        actions=actions,
        render_delay=render_delay,
        vary_seed=vary_seed,
        teaching_setup=teaching_setup,
        lesson_goal=lesson_goal,
    )


def _minigrid_names() -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    try:
        from minigrid.core.constants import (  # type: ignore[import-not-found]
            COLOR_TO_IDX,
            OBJECT_TO_IDX,
            STATE_TO_IDX,
        )
    except ImportError:
        return dict(_FALLBACK_OBJECTS), dict(_FALLBACK_COLORS), dict(_FALLBACK_STATES)
    return (
        {int(value): str(name) for name, value in OBJECT_TO_IDX.items()},
        {int(value): str(name) for name, value in COLOR_TO_IDX.items()},
        {int(value): str(name) for name, value in STATE_TO_IDX.items()},
    )
