"""Primitivas canónicas compartidas por los planificadores de búsqueda y decisión."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import heapq
from typing import NamedTuple

from hospital_planner.cost import buffer_step_cost, closing_penalty, waiting_step_cost
from hospital_planner.models import Action, HospitalConfig, Severity

DEFAULT_NOMINAL_DURATIONS: dict[Severity, int] = {3: 4, 2: 3, 1: 2}


class BoxSlot(NamedTuple):
    """Box ocupado representado canónicamente por tiempo restante y Gravedad."""

    remaining: int
    severity: Severity


@dataclass(frozen=True)
class CanonicalState:
    """Estado canónico de planificación con Quirófanos y Boxes ordenados."""

    tick: int
    operating_room_remaining: tuple[int, ...]
    box_remaining: tuple[BoxSlot, ...]
    waiting_3: int
    waiting_2: int
    waiting_1: int

    def waiting_count(self, severity: Severity) -> int:
        """Devuelve el número de Pacientes en Sala de espera para una Gravedad."""
        if severity == 3:
            return self.waiting_3
        if severity == 2:
            return self.waiting_2
        return self.waiting_1

    def free_operating_rooms(self, config: HospitalConfig) -> int:
        """Número de Quirófanos libres."""
        return config.operating_rooms - len(self.operating_room_remaining)

    def free_boxes(self, config: HospitalConfig) -> int:
        """Número de Boxes libres."""
        return config.boxes - len(self.box_remaining)

    def free_doctors(self, config: HospitalConfig) -> int:
        """Número de Doctores libres en el pool común."""
        used = (
            len(self.operating_room_remaining) * config.doctors_per_operating_room
            + len(self.box_remaining) * config.doctors_per_box
        )
        return config.doctors - used


def validate_nominal_durations(
    nominal_durations: Mapping[Severity, int] | None,
) -> dict[Severity, int]:
    """Valida y normaliza las duraciones nominales por Gravedad (3, 2, 1)."""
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
    return durations


def generate_valid_actions(
    state: CanonicalState,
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


def advance_rooms(
    post_or: tuple[int, ...],
    post_box: tuple[BoxSlot, ...],
    progress: int,
) -> tuple[tuple[int, ...], tuple[BoxSlot, ...]]:
    """Avanza los tiempos restantes de Quirófanos y Boxes según la variación de duración.

    - ``progress == 2``: duración corta (libera antes).
    - ``progress == 1``: duración nominal (avance estándar de 1 tick).
    - ``progress == 0``: duración prolongada (sin reducción de tiempo restante).
    """
    if progress == 0:
        return tuple(sorted(post_or)), tuple(sorted(post_box))

    next_or = tuple(sorted(rem - progress for rem in post_or if rem > progress))
    next_box = tuple(
        sorted(
            BoxSlot(slot.remaining - progress, slot.severity)
            for slot in post_box
            if slot.remaining > progress
        )
    )
    return next_or, next_box


def leaf_heuristic_cost(
    state: CanonicalState,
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
                # No puede iniciarse antes del cierre: restaurar recursos sin bloquearlos
                cost += rem_ticks * wait_w + close_w
                heapq.heappush(room_heap, room_avail)
                for doc_avail in popped_docs:
                    heapq.heappush(doctor_ready, doc_avail)
            else:
                cost += (start - state.tick) * wait_w
                finish = start + dur
                if finish > end_tick:
                    cost += close_w
                heapq.heappush(room_heap, finish)
                for _ in range(docs_needed):
                    heapq.heappush(doctor_ready, finish)

    return cost


def apply_action_step(
    state: CanonicalState,
    action: Action,
    config: HospitalConfig,
    nominal_durations: Mapping[Severity, int],
) -> tuple[CanonicalState, float]:
    """Aplica una acción válida y devuelve el estado posterior y su coste inmediato."""
    post_or = list(state.operating_room_remaining)
    if action.admit_severity_3 > 0:
        post_or.extend([nominal_durations[3]] * action.admit_severity_3)

    post_box = list(state.box_remaining)
    if action.admit_severity_2 > 0:
        post_box.extend(
            [BoxSlot(nominal_durations[2], 2)] * action.admit_severity_2
        )
    if action.admit_severity_1 > 0:
        post_box.extend(
            [BoxSlot(nominal_durations[1], 1)] * action.admit_severity_1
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

    post_state = CanonicalState(
        tick=state.tick + 1,
        operating_room_remaining=tuple(post_or),
        box_remaining=tuple(post_box),
        waiting_3=post_w3,
        waiting_2=post_w2,
        waiting_1=post_w1,
    )
    return post_state, immediate_cost


def shift_end_closing_cost(
    post_state: CanonicalState,
    next_or: tuple[int, ...],
    next_box: tuple[BoxSlot, ...],
    config: HospitalConfig,
) -> float:
    """Calcula la penalización total de cierre (no atendidos y horas extra) al fin de Jornada."""
    unattended: dict[Severity, int] = {
        3: post_state.waiting_3,
        2: post_state.waiting_2,
        1: post_state.waiting_1,
    }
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
    return unatt_cost + over_cost
