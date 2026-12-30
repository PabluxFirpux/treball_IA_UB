"""Planificador Expectimax por horizonte deslizante bajo incertidumbre.

Alterna nodos de decisión Max (admitir Pacientes o reservar Buffer) y nodos de
azar Chance (variación discretizada de duración corta/nominal/prolongada y
llegadas imprevistas de Pacientes de Gravedad 2 y 3), con límite de profundidad
configurable y evaluación heurística en nodos hoja.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import heapq
import math
import time
from typing import NamedTuple

from hospital_planner.cost import buffer_step_cost, closing_penalty, waiting_step_cost
from hospital_planner.models import (
    Action,
    HospitalConfig,
    HospitalState,
    Severity,
)
from hospital_planner.search import DEFAULT_NOMINAL_DURATIONS


@dataclass(frozen=True)
class DurationVariationProbs:
    """Probabilidades discretizadas de variación de duración en un nodo Chance.

    Por defecto: 20% corta, 60% nominal y 20% prolongada.
    """

    short: float = 0.20
    nominal: float = 0.60
    prolonged: float = 0.20

    def __post_init__(self) -> None:
        for name, prob in (
            ("short", self.short),
            ("nominal", self.nominal),
            ("prolonged", self.prolonged),
        ):
            if prob < 0.0 or prob > 1.0:
                raise ValueError(
                    f"La probabilidad '{name}' debe estar en [0, 1]; recibido {prob}"
                )
        total = self.short + self.nominal + self.prolonged
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"Las probabilidades de duración deben sumar 1.0; suma={total:.6f}"
            )


class _BoxSlot(NamedTuple):
    """Box ocupado representado canónicamente por tiempo restante y Gravedad."""

    remaining: int
    severity: Severity


@dataclass(frozen=True)
class _TreeState:
    """Estado canónico interno utilizado durante la evaluación del árbol Expectimax."""

    tick: int
    operating_room_remaining: tuple[int, ...]
    box_remaining: tuple[_BoxSlot, ...]
    waiting_3: int
    waiting_2: int
    waiting_1: int

    def free_operating_rooms(self, config: HospitalConfig) -> int:
        return config.operating_rooms - len(self.operating_room_remaining)

    def free_boxes(self, config: HospitalConfig) -> int:
        return config.boxes - len(self.box_remaining)

    def free_doctors(self, config: HospitalConfig) -> int:
        used = (
            len(self.operating_room_remaining) * config.doctors_per_operating_room
            + len(self.box_remaining) * config.doctors_per_box
        )
        return config.doctors - used


def _generate_valid_actions(
    state: _TreeState,
    config: HospitalConfig,
) -> list[Action]:
    """Genera todas las acciones factibles respetando Quirófanos, Boxes y Doctores."""
    free_or = state.free_operating_rooms(config)
    free_boxes = state.free_boxes(config)
    free_doctors = state.free_doctors(config)

    max_a3 = min(
        state.waiting_3,
        free_or,
        free_doctors // config.doctors_per_operating_room,
    )

    actions: list[Action] = []
    for a3 in range(max_a3 + 1):
        docs_after_3 = free_doctors - a3 * config.doctors_per_operating_room
        max_boxes_by_docs = docs_after_3 // config.doctors_per_box
        max_a2 = min(state.waiting_2, free_boxes, max_boxes_by_docs)
        for a2 in range(max_a2 + 1):
            rem_boxes = free_boxes - a2
            rem_box_docs = (
                docs_after_3 - a2 * config.doctors_per_box
            ) // config.doctors_per_box
            max_a1 = min(state.waiting_1, rem_boxes, rem_box_docs)
            for a1 in range(max_a1 + 1):
                actions.append(
                    Action(
                        admit_severity_3=a3,
                        admit_severity_2=a2,
                        admit_severity_1=a1,
                    )
                )
    return actions


def _leaf_heuristic_cost(
    state: _TreeState,
    config: HospitalConfig,
    nominal_durations: Mapping[Severity, int],
) -> float:
    """Estima el coste restante desde un nodo hoja considerando Doctores compartidos.

    Evalúa:
    1. Penalización inevitable de horas extra de Quirófanos y Boxes ya ocupados.
    2. Espera y cierre estimados de los Pacientes en Sala de espera mediante
       asignación voraz por Gravedad (3 > 2 > 1) respetando el pool de Doctores.
    """
    end_tick = config.shift_ticks
    if state.tick >= end_tick:
        return 0.0

    weights = config.cost_weights
    rem_ticks = end_tick - state.tick
    cost = 0.0

    # 1. Horas extra inevitables de atenciones ya en curso (no expulsivas)
    for rem in state.operating_room_remaining:
        if rem > rem_ticks:
            cost += weights.closing_severity_3
    for slot in state.box_remaining:
        if slot.remaining > rem_ticks:
            cost += weights.closing_weight(slot.severity)

    if state.waiting_3 == 0 and state.waiting_2 == 0 and state.waiting_1 == 0:
        return cost

    # 2. Tiempos de liberación más tempranos de Quirófanos, Boxes y Doctores
    or_ready: list[int] = [state.tick] * state.free_operating_rooms(config) + [
        state.tick + rem for rem in state.operating_room_remaining
    ]
    box_ready: list[int] = [state.tick] * state.free_boxes(config) + [
        state.tick + slot.remaining for slot in state.box_remaining
    ]
    doctor_ready: list[int] = [state.tick] * state.free_doctors(config)
    for rem in state.operating_room_remaining:
        doctor_ready.extend([state.tick + rem] * config.doctors_per_operating_room)
    for slot in state.box_remaining:
        doctor_ready.extend([state.tick + slot.remaining] * config.doctors_per_box)

    heapq.heapify(or_ready)
    heapq.heapify(box_ready)
    heapq.heapify(doctor_ready)

    waiting_by_sev: tuple[tuple[Severity, int], ...] = (
        (3, state.waiting_3),
        (2, state.waiting_2),
        (1, state.waiting_1),
    )

    for sev, count in waiting_by_sev:
        if count == 0:
            continue
        dur = nominal_durations[sev]
        wait_w = weights.wait_weight(sev)
        close_w = weights.closing_weight(sev)
        is_or = sev == 3
        room_heap = or_ready if is_or else box_ready
        docs_needed = (
            config.doctors_per_operating_room if is_or else config.doctors_per_box
        )

        if not room_heap or len(doctor_ready) < docs_needed:
            cost += count * (rem_ticks * wait_w + close_w)
            continue

        for _ in range(count):
            room_avail = heapq.heappop(room_heap)
            popped_docs = [heapq.heappop(doctor_ready) for _ in range(docs_needed)]
            start = max(room_avail, max(popped_docs))
            if start >= end_tick:
                cost += rem_ticks * wait_w + close_w
                heapq.heappush(room_heap, end_tick)
                for _ in range(docs_needed):
                    heapq.heappush(doctor_ready, end_tick)
            else:
                cost += (start - state.tick) * wait_w
                finish = start + dur
                if finish > end_tick:
                    cost += close_w
                heapq.heappush(room_heap, finish)
                for _ in range(docs_needed):
                    heapq.heappush(doctor_ready, finish)

    return cost


def _advance_rooms(
    post_or: tuple[int, ...],
    post_box: tuple[_BoxSlot, ...],
    progress: int,
) -> tuple[tuple[int, ...], tuple[_BoxSlot, ...]]:
    """Avanza los tiempos restantes de Quirófanos y Boxes según la variación de duración.

    - `progress == 2`: duración corta (libera antes).
    - `progress == 1`: duración nominal (avance estándar de 1 tick).
    - `progress == 0`: duración prolongada (sin reducción de tiempo restante).
    """
    if progress == 0:
        return tuple(sorted(post_or)), tuple(sorted(post_box))

    next_or = tuple(sorted(rem - progress for rem in post_or if rem > progress))
    next_box = tuple(
        sorted(
            _BoxSlot(slot.remaining - progress, slot.severity)
            for slot in post_box
            if slot.remaining > progress
        )
    )
    return next_or, next_box


class ExpectimaxPlanner:
    """Planificador Expectimax con nodos Max y Chance por horizonte deslizante."""

    def __init__(
        self,
        depth: int = 2,
        duration_probs: DurationVariationProbs | tuple[float, float, float] | None = None,
        arrival_prob_severity_3: float = 0.15,
        arrival_prob_severity_2: float = 0.25,
        nominal_durations: Mapping[Severity, int] | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError(f"`depth` debe ser >= 1; recibido {depth}")

        if duration_probs is None:
            parsed_probs = DurationVariationProbs()
        elif isinstance(duration_probs, DurationVariationProbs):
            parsed_probs = duration_probs
        else:
            if len(duration_probs) != 3:
                raise ValueError(
                    "duration_probs debe tener exactamente 3 valores (corta, nominal, prolongada)"
                )
            parsed_probs = DurationVariationProbs(
                short=duration_probs[0],
                nominal=duration_probs[1],
                prolonged=duration_probs[2],
            )

        if not (0.0 <= arrival_prob_severity_3 <= 1.0):
            raise ValueError(
                f"`arrival_prob_severity_3` debe estar en [0, 1]; recibido {arrival_prob_severity_3}"
            )
        if not (0.0 <= arrival_prob_severity_2 <= 1.0):
            raise ValueError(
                f"`arrival_prob_severity_2` debe estar en [0, 1]; recibido {arrival_prob_severity_2}"
            )

        durations = (
            dict(DEFAULT_NOMINAL_DURATIONS)
            if nominal_durations is None
            else dict(nominal_durations)
        )
        for sev in (3, 2, 1):
            if sev not in durations or durations[sev] < 1:
                raise ValueError(
                    f"Duración nominal inválida para Gravedad {sev}: {durations.get(sev)}"
                )

        self._depth = depth
        self._duration_probs = parsed_probs
        self._arrival_prob_3 = arrival_prob_severity_3
        self._arrival_prob_2 = arrival_prob_severity_2
        self._nominal_durations = durations

        # Precalcular ramas de llegadas con probabilidad positiva
        p3 = arrival_prob_severity_3
        p2 = arrival_prob_severity_2
        raw_arrivals = (
            (0, 0, (1.0 - p3) * (1.0 - p2)),
            (0, 1, (1.0 - p3) * p2),
            (1, 0, p3 * (1.0 - p2)),
            (1, 1, p3 * p2),
        )
        self._arrival_outcomes: tuple[tuple[int, int, float], ...] = tuple(
            item for item in raw_arrivals if item[2] > 0.0
        )

        raw_durations = (
            (2, parsed_probs.short),
            (1, parsed_probs.nominal),
            (0, parsed_probs.prolonged),
        )
        self._duration_outcomes: tuple[tuple[int, float], ...] = tuple(
            item for item in raw_durations if item[1] > 0.0
        )

        self.total_nodes_evaluated: int = 0
        self.total_planning_time_seconds: float = 0.0
        self.decisions_made: int = 0
        self.last_nodes_evaluated: int = 0
        self.last_decision_time_seconds: float = 0.0

    @property
    def name(self) -> str:
        """Nombre identificativo de la política."""
        return "expectimax"

    @property
    def depth(self) -> int:
        """Profundidad máxima en niveles Max-Chance."""
        return self._depth

    @property
    def duration_probs(self) -> DurationVariationProbs:
        """Probabilidades discretizadas de variación de duración."""
        return self._duration_probs

    @property
    def arrival_prob_severity_3(self) -> float:
        """Probabilidad por tick de llegada imprevista de Gravedad 3."""
        return self._arrival_prob_3

    @property
    def arrival_prob_severity_2(self) -> float:
        """Probabilidad por tick de llegada imprevista de Gravedad 2."""
        return self._arrival_prob_2

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        """Selecciona la acción que maximiza la utilidad esperada (-coste esperado)."""
        start_time = time.perf_counter()
        self.decisions_made += 1

        if (
            state.waiting_severity_3 == 0
            and state.waiting_severity_2 == 0
            and state.waiting_severity_1 == 0
        ):
            elapsed = time.perf_counter() - start_time
            self.last_nodes_evaluated = 1
            self.last_decision_time_seconds = elapsed
            self.total_nodes_evaluated += 1
            self.total_planning_time_seconds += elapsed
            return Action()

        root = _TreeState(
            tick=state.tick,
            operating_room_remaining=tuple(sorted(state.operating_room_remaining)),
            box_remaining=tuple(sorted(_BoxSlot(rem, 1) for rem in state.box_remaining)),
            waiting_3=state.waiting_severity_3,
            waiting_2=state.waiting_severity_2,
            waiting_1=state.waiting_severity_1,
        )

        memo: dict[tuple[_TreeState, int], float] = {}
        nodes_counter = [0]

        best_action = Action()
        best_utility = float("-inf")
        best_tie_key = (-1, -1, -1)

        nodes_counter[0] += 1  # Nodo Max raíz
        for action in _generate_valid_actions(root, config):
            utility = self._evaluate_action(
                root, action, self._depth, config, memo, nodes_counter
            )
            tie_key = (
                action.admit_severity_3,
                action.admit_severity_2,
                action.admit_severity_1,
            )
            if utility > best_utility + 1e-9 or (
                abs(utility - best_utility) <= 1e-9 and tie_key > best_tie_key
            ):
                best_utility = utility
                best_action = action
                best_tie_key = tie_key

        elapsed = time.perf_counter() - start_time
        self.last_nodes_evaluated = nodes_counter[0]
        self.last_decision_time_seconds = elapsed
        self.total_nodes_evaluated += nodes_counter[0]
        self.total_planning_time_seconds += elapsed
        return best_action

    def _max_value(
        self,
        state: _TreeState,
        remaining_depth: int,
        config: HospitalConfig,
        memo: dict[tuple[_TreeState, int], float],
        nodes_counter: list[int],
    ) -> float:
        """Evalúa un nodo Max devolviendo la máxima utilidad esperada (-coste)."""
        cache_key = (state, remaining_depth)
        if cache_key in memo:
            return memo[cache_key]

        nodes_counter[0] += 1

        if state.tick >= config.shift_ticks or remaining_depth == 0:
            value = -_leaf_heuristic_cost(state, config, self._nominal_durations)
            memo[cache_key] = value
            return value

        best_utility = float("-inf")
        for action in _generate_valid_actions(state, config):
            utility = self._evaluate_action(
                state, action, remaining_depth, config, memo, nodes_counter
            )
            if utility > best_utility:
                best_utility = utility

        memo[cache_key] = best_utility
        return best_utility

    def _evaluate_action(
        self,
        state: _TreeState,
        action: Action,
        remaining_depth: int,
        config: HospitalConfig,
        memo: dict[tuple[_TreeState, int], float],
        nodes_counter: list[int],
    ) -> float:
        """Aplica una acción en el nodo Max y delega la transición aleatoria al nodo Chance."""
        post_or = list(state.operating_room_remaining)
        if action.admit_severity_3 > 0:
            post_or.extend([self._nominal_durations[3]] * action.admit_severity_3)

        post_box = list(state.box_remaining)
        if action.admit_severity_2 > 0:
            post_box.extend(
                [_BoxSlot(self._nominal_durations[2], 2)] * action.admit_severity_2
            )
        if action.admit_severity_1 > 0:
            post_box.extend(
                [_BoxSlot(self._nominal_durations[1], 1)] * action.admit_severity_1
            )

        post_w3 = state.waiting_3 - action.admit_severity_3
        post_w2 = state.waiting_2 - action.admit_severity_2
        post_w1 = state.waiting_1 - action.admit_severity_1

        post_waiting: dict[Severity, int] = {3: post_w3, 2: post_w2, 1: post_w1}
        step_wait_cost, _ = waiting_step_cost(post_waiting, config.cost_weights)

        busy_or = len(post_or)
        busy_boxes = len(post_box)
        used_doctors = (
            busy_or * config.doctors_per_operating_room
            + busy_boxes * config.doctors_per_box
        )
        buf_eval = buffer_step_cost(
            free_operating_rooms=config.operating_rooms - busy_or,
            free_boxes=config.boxes - busy_boxes,
            free_doctors=config.doctors - used_doctors,
            config=config,
        )
        immediate_cost = step_wait_cost + buf_eval.total_cost

        expected_future_utility = self._chance_value(
            next_tick=state.tick + 1,
            post_or=tuple(post_or),
            post_box=tuple(post_box),
            post_w3=post_w3,
            post_w2=post_w2,
            post_w1=post_w1,
            remaining_depth=remaining_depth - 1,
            config=config,
            memo=memo,
            nodes_counter=nodes_counter,
        )
        return -immediate_cost + expected_future_utility

    def _chance_value(
        self,
        *,
        next_tick: int,
        post_or: tuple[int, ...],
        post_box: tuple[_BoxSlot, ...],
        post_w3: int,
        post_w2: int,
        post_w1: int,
        remaining_depth: int,
        config: HospitalConfig,
        memo: dict[tuple[_TreeState, int], float],
        nodes_counter: list[int],
    ) -> float:
        """Evalúa un nodo Chance combinando variación de duración y llegadas urgentes."""
        nodes_counter[0] += 1

        # Si no hay Quirófanos ni Boxes ocupados, la variación de duración no cambia el estado
        if not post_or and not post_box:
            duration_branches: tuple[tuple[int, float], ...] = ((1, 1.0),)
        else:
            duration_branches = self._duration_outcomes

        expected_utility = 0.0
        is_shift_end = next_tick >= config.shift_ticks

        for progress, dur_prob in duration_branches:
            next_or, next_box = _advance_rooms(post_or, post_box, progress)

            if is_shift_end:
                unattended: dict[Severity, int] = {3: post_w3, 2: post_w2, 1: post_w1}
                overtime: dict[Severity, int] = {
                    3: len(next_or),
                    2: sum(1 for slot in next_box if slot.severity == 2),
                    1: sum(1 for slot in next_box if slot.severity == 1),
                }
                unatt_cost, over_cost = closing_penalty(
                    unattended_by_severity=unattended,
                    overtime_by_severity=overtime,
                    weights=config.cost_weights,
                )
                expected_utility += dur_prob * -(unatt_cost + over_cost)
                continue

            for arr_3, arr_2, arr_prob in self._arrival_outcomes:
                branch_prob = dur_prob * arr_prob
                next_state = _TreeState(
                    tick=next_tick,
                    operating_room_remaining=next_or,
                    box_remaining=next_box,
                    waiting_3=post_w3 + arr_3,
                    waiting_2=post_w2 + arr_2,
                    waiting_1=post_w1,
                )
                child_utility = self._max_value(
                    next_state, remaining_depth, config, memo, nodes_counter
                )
                expected_utility += branch_prob * child_utility

        return expected_utility
