"""Motor de simulación discreta no expulsiva de una Jornada hospitalaria."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from hospital_planner.cost import (
    SEVERITIES,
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
    """Seguimiento interno de un Paciente actualmente atendido en Quirófano o Box."""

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


def _build_state(
    tick: int,
    operating_rooms: Sequence[_ActiveTreatment | None],
    boxes: Sequence[_ActiveTreatment | None],
    queues: dict[Severity, deque[Patient]],
) -> HospitalState:
    """Construye el estado observable canónico en un tick sin exponer duraciones reales."""
    return HospitalState(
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


def _admit_patients(
    queue: deque[Patient],
    slots: list[_ActiveTreatment | None],
    count: int,
    resource_kind: ResourceKind,
    doctors_per_slot: int,
    tick: int,
    shift_ticks: int,
    assignments: list[AssignmentRecord],
) -> None:
    """Admite ``count`` Pacientes de ``queue`` en los primeros huecos libres de ``slots``."""
    for _ in range(count):
        patient = queue.popleft()
        slot_idx = slots.index(None)
        actual_dur = patient.effective_actual_duration
        slots[slot_idx] = _ActiveTreatment(
            patient=patient,
            resource_kind=resource_kind,
            resource_index=slot_idx,
            doctors_used=doctors_per_slot,
            start_tick=tick,
            nominal_remaining=patient.nominal_duration,
            actual_remaining=actual_dur,
        )
        assignments.append(
            AssignmentRecord(
                patient_id=patient.patient_id,
                severity=patient.severity,
                resource_kind=resource_kind,
                resource_index=slot_idx,
                doctors_used=doctors_per_slot,
                arrival_tick=patient.arrival_tick,
                start_tick=tick,
                end_tick=tick + actual_dur,
                wait_ticks=tick - patient.arrival_tick,
                nominal_duration=patient.nominal_duration,
                actual_duration=actual_dur,
                completed_within_shift=(tick + actual_dur) <= shift_ticks,
            )
        )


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

    queues: dict[Severity, deque[Patient]] = {3: deque(), 2: deque(), 1: deque()}
    operating_rooms: list[_ActiveTreatment | None] = [None] * config.operating_rooms
    boxes: list[_ActiveTreatment | None] = [None] * config.boxes

    assignments: list[AssignmentRecord] = []
    snapshots: list[TickSnapshot] = []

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

        # 2. Estado observable y decisión de la política
        pre_state = _build_state(tick, operating_rooms, boxes, queues)
        action = planner.choose_action(pre_state, config)
        _validate_action(action, pre_state, config)

        # 3. Admisiones no expulsivas en Quirófanos (Gravedad 3) y Boxes (Gravedad 2 y 1)
        _admit_patients(
            queue=queues[3],
            slots=operating_rooms,
            count=action.admit_severity_3,
            resource_kind="operating_room",
            doctors_per_slot=config.doctors_per_operating_room,
            tick=tick,
            shift_ticks=config.shift_ticks,
            assignments=assignments,
        )
        for severity, count in (
            (2, action.admit_severity_2),
            (1, action.admit_severity_1),
        ):
            _admit_patients(
                queue=queues[severity],
                slots=boxes,
                count=count,
                resource_kind="box",
                doctors_per_slot=config.doctors_per_box,
                tick=tick,
                shift_ticks=config.shift_ticks,
                assignments=assignments,
            )

        # 4. Contabilización de esperas y Buffer durante el tick actual
        post_state = _build_state(tick, operating_rooms, boxes, queues)
        waiting_counts = post_state.waiting_counts
        for sev in SEVERITIES:
            wait_ticks_by_severity[sev] += waiting_counts[sev]
            for waiting_patient in queues[sev]:
                prev_sev, prev_wait = patient_waits[waiting_patient.patient_id]
                patient_waits[waiting_patient.patient_id] = (prev_sev, prev_wait + 1)

        step_wait_cost, step_wait_by_sev = waiting_step_cost(
            waiting_counts, config.cost_weights
        )
        for sev in SEVERITIES:
            waiting_cost_by_severity[sev] += step_wait_by_sev[sev]

        buf_eval = buffer_step_cost(
            free_operating_rooms=post_state.free_operating_rooms(config),
            free_boxes=post_state.free_boxes(config),
            free_doctors=post_state.free_doctors(config),
            config=config,
        )
        buffer_or_cost_total += buf_eval.operating_room_cost
        buffer_box_cost_total += buf_eval.box_cost
        if buf_eval.operating_room_violated:
            buffer_or_violations += 1
        if buf_eval.box_violated:
            buffer_box_violations += 1

        snapshots.append(
            TickSnapshot(
                tick=tick,
                busy_operating_rooms=post_state.busy_operating_rooms,
                busy_boxes=post_state.busy_boxes,
                used_doctors=post_state.used_doctors(config),
                waiting_by_severity=waiting_counts,
                buffer_operating_room_violated=buf_eval.operating_room_violated,
                buffer_box_violated=buf_eval.box_violated,
                step_waiting_cost=step_wait_cost,
                step_buffer_cost=buf_eval.total_cost,
            )
        )

        # 5. Avance del reloj y liberación de Quirófanos y Boxes finalizados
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

    # 6. Cierre de Jornada: Pacientes no atendidos y en horas extra
    unattended_ids: list[str] = []
    unattended_by_sev: dict[Severity, int] = {3: 0, 2: 0, 1: 0}
    for sev in SEVERITIES:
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

    waits_per_sev: dict[Severity, list[int]] = {3: [], 2: [], 1: []}
    for sev, wait_ticks in patient_waits.values():
        waits_per_sev[sev].append(wait_ticks)

    max_wait_by_severity: dict[Severity, int] = {
        sev: (max(waits_per_sev[sev]) if waits_per_sev[sev] else 0)
        for sev in SEVERITIES
    }
    mean_wait_by_severity: dict[Severity, float] = {
        sev: (
            sum(waits_per_sev[sev]) / len(waits_per_sev[sev])
            if waits_per_sev[sev]
            else 0.0
        )
        for sev in SEVERITIES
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
