"""Función de coste compartida por el simulador y todas las políticas de IA."""

from __future__ import annotations

from collections.abc import Mapping

from hospital_planner.models import CostWeights, HospitalConfig, Severity


def waiting_step_cost(
    waiting_by_severity: Mapping[Severity, int],
    weights: CostWeights,
) -> tuple[float, dict[Severity, float]]:
    """Calcula el coste de espera de un tick desglosado por Gravedad."""
    by_severity: dict[Severity, float] = {
        3: waiting_by_severity.get(3, 0) * weights.wait_severity_3,
        2: waiting_by_severity.get(2, 0) * weights.wait_severity_2,
        1: waiting_by_severity.get(1, 0) * weights.wait_severity_1,
    }
    return sum(by_severity.values()), by_severity


def buffer_step_cost(
    free_operating_rooms: int,
    free_boxes: int,
    free_doctors: int,
    config: HospitalConfig,
) -> tuple[float, float, bool, bool]:
    """Evalúa las violaciones blandas de Buffer en un tick.

    Devuelve ``(coste_buffer_or, coste_buffer_box, violado_or, violado_box)``.
    """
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

    or_cost = weights.buffer_operating_room_penalty if or_violated else 0.0
    box_cost = weights.buffer_box_penalty if box_violated else 0.0
    return or_cost, box_cost, or_violated, box_violated


def closing_penalty(
    unattended_by_severity: Mapping[Severity, int],
    overtime_by_severity: Mapping[Severity, int],
    weights: CostWeights,
) -> tuple[float, float]:
    """Calcula la penalización de cierre de Jornada y horas extra.

    Devuelve ``(coste_no_atendidos, coste_horas_extra)``.
    """
    unattended_cost = (
        unattended_by_severity.get(3, 0) * weights.closing_severity_3
        + unattended_by_severity.get(2, 0) * weights.closing_severity_2
        + unattended_by_severity.get(1, 0) * weights.closing_severity_1
    )
    overtime_cost = (
        overtime_by_severity.get(3, 0) * weights.closing_severity_3
        + overtime_by_severity.get(2, 0) * weights.closing_severity_2
        + overtime_by_severity.get(1, 0) * weights.closing_severity_1
    )
    return unattended_cost, overtime_cost
