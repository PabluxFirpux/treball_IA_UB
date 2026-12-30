"""Motor de simulación discreta no expulsiva de una Jornada hospitalaria."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from hospital_planner.cost import (
    buffer_step_cost,
    closing_penalty,
    waiting_step_cost,
)
from hospital_planner.models import (
    Action,
    AssignmentRecord,
    CostBreakdown,
    HospitalConfig,
    HospitalState,
    Patient,
    ResourceKind,
    Severity,
    SimulationResult,
    TickSnapshot,
)
from hospital_planner.planner import Planner


@dataclass
class _ActiveTreatment:
    """Seguimiento interno de un Paciente actualmente atendido en sala."""

    patient: Patient
    resource_kind: ResourceKind
    resource_index: int
    doctors_used: int
    start_tick: int
    nominal_remaining: int
    actual_remaining: int


def _validate_patients(patients: Sequence[Patient]) -> None:
    """Comprueba que todos los identificadores de Paciente sean únicos."""
    seen: set[str] = set()
    for patient in patients:
        if patient.patient_id in seen:
            raise ValueError(
                f"Identificador de Paciente duplicado: {patient.patient_id}"
            )
        seen.add(patient.patient_id)


def _validate_action(
    action: Action,
    state: HospitalState,
    config: HospitalConfig,
) -> None:
    """Valida que la acción propuesta respete colas y capacidades físicas."""
    if action.admit_severity_3 > state.waiting_severity_3:
        raise ValueError("La acción admite más Pacientes de Gravedad 3 que en espera")
    if action.admit_severity_2 > state.waiting_severity_2:
        raise ValueError("La acción admite más Pacientes de Gravedad 2 que en espera")
    if action.admit_severity_1 > state.waiting_severity_1:
        raise ValueError("La acción admite más Pacientes de Gravedad 1 que en espera")

    if action.admit_severity_3 > state.free_operating_rooms(config):
        raise ValueError("La acción supera los Quirófanos libres disponibles")

    total_box_admissions = action.admit_severity_2 + action.admit_severity_1
    if total_box_admissions > state.free_boxes(config):
        raise ValueError("La acción supera los Boxes libres disponibles")

    doctors_needed = (
        action.admit_severity_3 * config.doctors_per_operating_room
        + total_box_admissions * config.doctors_per_box
    )
    if doctors_needed > state.free_doctors(config):
        raise ValueError("La acción supera los Doctores libres disponibles")


def run_simulation(
    config: HospitalConfig,
    patients: Sequence[Patient],
    planner: Planner,
) -> SimulationResult:
    """Ejecuta una Jornada completa tick a tick bajo la política indicada.

    Aplica estrictamente la regla no expulsiva (ninguna atención se interrumpe
    antes de su duración real), respeta las capacidades configuradas de
    Quirófanos, Boxes y Doctores, y calcula el desglose exacto de costes.
    """
    _validate_patients(patients)

    arrivals_by_tick: dict[int, list[Patient]] = {}
    for patient in patients:
        if patient.arrival_tick < config.shift_ticks:
            arrivals_by_tick.setdefault(patient.arrival_tick, []).append(patient)

    queues: dict[Severity, deque[Patient]] = {
        3: deque(),
        2: deque(),
        1: deque(),
    }
    operating_rooms: list[_ActiveTreatment | None] = [None] * config.operating_rooms
    boxes: list[_ActiveTreatment | None] = [None] * config.boxes

    assignments: list[AssignmentRecord] = []
    snapshots: list[TickSnapshot] = []

    # Seguimiento de esperas acumuladas por paciente para métricas de cierre
    patient_waits: dict[str, tuple[Severity, int]] = {}
    wait_ticks_by_severity: dict[Severity, int] = {3: 0, 2: 0, 1: 0}
    waiting_cost_by_severity: dict[Severity, float] = {3: 0.0, 2: 0.0, 1: 0.0}

    buffer_or_cost_total = 0.0
    buffer_box_cost_total = 0.0
    buffer_or_violations = 0
    buffer_box_violations = 0

    for tick in range(config.shift_ticks):
        # 1. Llegadas del tick actual
        for arriving in arrivals_by_tick.get(tick, ()):
            queues[arriving.severity].append(arriving)
            patient_waits[arriving.patient_id] = (arriving.severity, 0)

        # 2. Construcción del estado observable canónico (sin exponer duraciones reales)
        state = HospitalState(
            tick=tick,
            operating_room_remaining=tuple(
                sorted(
                    slot.nominal_remaining
                    for slot in operating_rooms
                    if slot is not None
                )
            ),
            box_remaining=tuple(
                sorted(slot.nominal_remaining for slot in boxes if slot is not None)
            ),
            waiting_severity_3=len(queues[3]),
            waiting_severity_2=len(queues[2]),
            waiting_severity_1=len(queues[1]),
        )

        # 3. Decisión de la política y validación de invariantes
        action = planner.choose_action(state, config)
        _validate_action(action, state, config)

        # 4. Admisiones no expulsivas en Quirófanos (Gravedad 3) y Boxes (Gravedad 2 y 1)
        for _ in range(action.admit_severity_3):
            patient = queues[3].popleft()
            room_idx = operating_rooms.index(None)
            actual_dur = patient.effective_actual_duration
            operating_rooms[room_idx] = _ActiveTreatment(
                patient=patient,
                resource_kind="operating_room",
                resource_index=room_idx,
                doctors_used=config.doctors_per_operating_room,
                start_tick=tick,
                nominal_remaining=patient.nominal_duration,
                actual_remaining=actual_dur,
            )
            assignments.append(
                AssignmentRecord(
                    patient_id=patient.patient_id,
                    severity=patient.severity,
                    resource_kind="operating_room",
                    resource_index=room_idx,
                    doctors_used=config.doctors_per_operating_room,
                    arrival_tick=patient.arrival_tick,
                    start_tick=tick,
                    end_tick=tick + actual_dur,
                    wait_ticks=tick - patient.arrival_tick,
                    nominal_duration=patient.nominal_duration,
                    actual_duration=actual_dur,
                    completed_within_shift=(tick + actual_dur) <= config.shift_ticks,
                )
            )

        for severity, count in (
            (2, action.admit_severity_2),
            (1, action.admit_severity_1),
        ):
            for _ in range(count):
                patient = queues[severity].popleft()
                box_idx = boxes.index(None)
                actual_dur = patient.effective_actual_duration
                boxes[box_idx] = _ActiveTreatment(
                    patient=patient,
                    resource_kind="box",
                    resource_index=box_idx,
                    doctors_used=config.doctors_per_box,
                    start_tick=tick,
                    nominal_remaining=patient.nominal_duration,
                    actual_remaining=actual_dur,
                )
                assignments.append(
                    AssignmentRecord(
                        patient_id=patient.patient_id,
                        severity=patient.severity,
                        resource_kind="box",
                        resource_index=box_idx,
                        doctors_used=config.doctors_per_box,
                        arrival_tick=patient.arrival_tick,
                        start_tick=tick,
                        end_tick=tick + actual_dur,
                        wait_ticks=tick - patient.arrival_tick,
                        nominal_duration=patient.nominal_duration,
                        actual_duration=actual_dur,
                        completed_within_shift=(tick + actual_dur)
                        <= config.shift_ticks,
                    )
                )

        # 5. Contabilización de esperas y Buffer durante el tick actual
        waiting_counts: dict[Severity, int] = {
            3: len(queues[3]),
            2: len(queues[2]),
            1: len(queues[1]),
        }
        for sev in (3, 2, 1):
            wait_ticks_by_severity[sev] += waiting_counts[sev]
            for waiting_patient in queues[sev]:
                prev_sev, prev_wait = patient_waits[waiting_patient.patient_id]
                patient_waits[waiting_patient.patient_id] = (prev_sev, prev_wait + 1)

        step_wait_cost, step_wait_by_sev = waiting_step_cost(
            waiting_counts, config.cost_weights
        )
        for sev in (3, 2, 1):
            waiting_cost_by_severity[sev] += step_wait_by_sev[sev]

        busy_or = sum(1 for slot in operating_rooms if slot is not None)
        busy_boxes = sum(1 for slot in boxes if slot is not None)
        used_doctors = (
            busy_or * config.doctors_per_operating_room
            + busy_boxes * config.doctors_per_box
        )
        free_or = config.operating_rooms - busy_or
        free_boxes = config.boxes - busy_boxes
        free_doctors = config.doctors - used_doctors

        or_buf_cost, box_buf_cost, or_violated, box_violated = buffer_step_cost(
            free_operating_rooms=free_or,
            free_boxes=free_boxes,
            free_doctors=free_doctors,
            config=config,
        )
        buffer_or_cost_total += or_buf_cost
        buffer_box_cost_total += box_buf_cost
        if or_violated:
            buffer_or_violations += 1
        if box_violated:
            buffer_box_violations += 1

        snapshots.append(
            TickSnapshot(
                tick=tick,
                busy_operating_rooms=busy_or,
                busy_boxes=busy_boxes,
                used_doctors=used_doctors,
                waiting_by_severity=waiting_counts,
                buffer_operating_room_violated=or_violated,
                buffer_box_violated=box_violated,
                step_waiting_cost=step_wait_cost,
                step_buffer_cost=or_buf_cost + box_buf_cost,
            )
        )

        # 6. Avance del reloj y liberación de salas finalizadas
        for room_list in (operating_rooms, boxes):
            for idx, slot in enumerate(room_list):
                if slot is None:
                    continue
                slot.actual_remaining -= 1
                if slot.actual_remaining <= 0:
                    room_list[idx] = None
                else:
                    # Si la intervención se prolonga más allá de lo nominal,
                    # el planificador solo observa que sigue ocupada (>= 1 tick).
                    slot.nominal_remaining = max(1, slot.nominal_remaining - 1)

    # 7. Cierre de Jornada: Pacientes no atendidos y en horas extra
    unattended_ids: list[str] = []
    unattended_by_sev: dict[Severity, int] = {3: 0, 2: 0, 1: 0}
    for sev in (3, 2, 1):
        for patient in queues[sev]:
            unattended_ids.append(patient.patient_id)
            unattended_by_sev[sev] += 1

    overtime_ids: list[str] = []
    overtime_by_sev: dict[Severity, int] = {3: 0, 2: 0, 1: 0}
    for room_list in (operating_rooms, boxes):
        for slot in room_list:
            if slot is not None:
                overtime_ids.append(slot.patient.patient_id)
                overtime_by_sev[slot.patient.severity] += 1

    unattended_closing_cost, overtime_closing_cost = closing_penalty(
        unattended_by_severity=unattended_by_sev,
        overtime_by_severity=overtime_by_sev,
        weights=config.cost_weights,
    )

    total_waiting_cost = sum(waiting_cost_by_severity.values())
    total_buffer_cost = buffer_or_cost_total + buffer_box_cost_total
    total_closing_cost = unattended_closing_cost + overtime_closing_cost
    total_cost = total_waiting_cost + total_buffer_cost + total_closing_cost

    # Métricas de espera máxima y media por Gravedad
    waits_per_sev: dict[Severity, list[int]] = {3: [], 2: [], 1: []}
    for sev, wait_ticks in patient_waits.values():
        waits_per_sev[sev].append(wait_ticks)

    max_wait_by_severity: dict[Severity, int] = {
        sev: (max(waits_per_sev[sev]) if waits_per_sev[sev] else 0)
        for sev in (3, 2, 1)
    }
    mean_wait_by_severity: dict[Severity, float] = {
        sev: (
            sum(waits_per_sev[sev]) / len(waits_per_sev[sev])
            if waits_per_sev[sev]
            else 0.0
        )
        for sev in (3, 2, 1)
    }

    breakdown = CostBreakdown(
        waiting_cost_by_severity=waiting_cost_by_severity,
        total_waiting_cost=total_waiting_cost,
        buffer_operating_room_cost=buffer_or_cost_total,
        buffer_box_cost=buffer_box_cost_total,
        total_buffer_cost=total_buffer_cost,
        unattended_closing_cost=unattended_closing_cost,
        overtime_closing_cost=overtime_closing_cost,
        total_closing_cost=total_closing_cost,
        total_cost=total_cost,
    )

    return SimulationResult(
        policy_name=planner.name,
        config=config,
        assignments=tuple(assignments),
        unattended_patient_ids=tuple(unattended_ids),
        overtime_patient_ids=tuple(overtime_ids),
        snapshots=tuple(snapshots),
        wait_ticks_by_severity=wait_ticks_by_severity,
        max_wait_by_severity=max_wait_by_severity,
        mean_wait_by_severity=mean_wait_by_severity,
        buffer_operating_room_violations=buffer_or_violations,
        buffer_box_violations=buffer_box_violations,
        cost_breakdown=breakdown,
    )
