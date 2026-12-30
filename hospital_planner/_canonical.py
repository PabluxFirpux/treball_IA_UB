"""Primitivas canónicas compartidas por los planificadores de búsqueda y decisión."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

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
