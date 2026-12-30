"""Función de coste compartida por el simulador y todas las políticas de IA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from hospital_planner.models import CostWeights, HospitalConfig, Severity

SEVERITIES: tuple[Severity, ...] = (3, 2, 1)


@dataclass(frozen=True)
class BufferStepCost:
    """Resultado de evaluar las penalizaciones blandas de Buffer en un tick."""

    operating_room_cost: float
    box_cost: float
    operating_room_violated: bool
    box_violated: bool

    @property
    def total_cost(self) -> float:
        """Suma de las penalizaciones de Buffer de Quirófano y Box."""
        return self.operating_room_cost + self.box_cost


def waiting_step_cost(
    waiting_by_severity: Mapping[Severity, int],
    weights: CostWeights,
) -> tuple[float, dict[Severity, float]]:
    """Calcula el coste de espera de un tick desglosado por Gravedad."""
    by_severity: dict[Severity, float] = {
        sev: waiting_by_severity.get(sev, 0) * weights.wait_weight(sev)
        for sev in SEVERITIES
    }
    return sum(by_severity.values()), by_severity


def buffer_step_cost(
    free_operating_rooms: int,
    free_boxes: int,
    free_doctors: int,
    config: HospitalConfig,
) -> BufferStepCost:
    """Evalúa las violaciones blandas de Buffer de Quirófano y Box en un tick."""
    target = config.buffer_target
    weights = config.cost_weights

    or_violated = False
    if target.min_free_operating_rooms > 0:
        needed_or_doctors = (
            target.min_free_operating_rooms * config.doctors_per_operating_room
        )
        or_violated = (
            free_operating_rooms < target.min_free_operating_rooms
            or free_doctors < needed_or_doctors
        )

    box_violated = False
    if target.min_free_boxes > 0:
        needed_box_doctors = target.min_free_boxes * config.doctors_per_box
        box_violated = (
            free_boxes < target.min_free_boxes
            or free_doctors < needed_box_doctors
        )

    return BufferStepCost(
        operating_room_cost=(
            weights.buffer_operating_room_penalty if or_violated else 0.0
        ),
        box_cost=weights.buffer_box_penalty if box_violated else 0.0,
        operating_room_violated=or_violated,
        box_violated=box_violated,
    )


def _weighted_closing_sum(
    counts_by_severity: Mapping[Severity, int],
    weights: CostWeights,
) -> float:
    """Suma ponderada de penalizaciones de cierre por Gravedad."""
    return sum(
        counts_by_severity.get(sev, 0) * weights.closing_weight(sev)
        for sev in SEVERITIES
    )


def closing_penalty(
    unattended_by_severity: Mapping[Severity, int],
    overtime_by_severity: Mapping[Severity, int],
    weights: CostWeights,
) -> tuple[float, float]:
    """Calcula la penalización de cierre de Jornada y horas extra.

    Devuelve ``(coste_no_atendidos, coste_horas_extra)``.
    """
    return (
        _weighted_closing_sum(unattended_by_severity, weights),
        _weighted_closing_sum(overtime_by_severity, weights),
    )
