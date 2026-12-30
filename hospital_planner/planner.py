"""Interfaz común de planificadores y política base Greedy."""

from __future__ import annotations

from typing import Protocol

from hospital_planner.models import Action, HospitalConfig, HospitalState


class Planner(Protocol):
    """Protocolo común que implementan todas las políticas planificadoras."""

    @property
    def name(self) -> str:
        """Nombre identificativo de la política."""
        ...

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        """Selecciona cuántas admisiones por Gravedad realizar en el tick actual."""
        ...


class GreedyPlanner:
    """Política ingenua de referencia: admite por prioridad 3 > 2 > 1 sin Buffer."""

    @property
    def name(self) -> str:
        """Devuelve el nombre de la política."""
        return "greedy"

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        """Admite inmediatamente en orden de Gravedad 3 > 2 > 1 sin reservar Buffer."""
        free_or = state.free_operating_rooms(config)
        free_boxes = state.free_boxes(config)
        free_doctors = state.free_doctors(config)

        # 1. Gravedad 3 -> Quirófanos consumiendo doctors_per_operating_room Doctores
        max_or_by_doctors = free_doctors // config.doctors_per_operating_room
        admit_3 = min(state.waiting_severity_3, free_or, max_or_by_doctors)
        free_doctors -= admit_3 * config.doctors_per_operating_room

        # 2. Gravedad 2 -> Boxes consumiendo doctors_per_box Doctores
        max_boxes_by_doctors = free_doctors // config.doctors_per_box
        admit_2 = min(state.waiting_severity_2, free_boxes, max_boxes_by_doctors)
        free_boxes -= admit_2
        free_doctors -= admit_2 * config.doctors_per_box

        # 3. Gravedad 1 -> Boxes restantes con los Doctores disponibles
        max_boxes_by_doctors = free_doctors // config.doctors_per_box
        admit_1 = min(state.waiting_severity_1, free_boxes, max_boxes_by_doctors)

        return Action(
            admit_severity_3=admit_3,
            admit_severity_2=admit_2,
            admit_severity_1=admit_1,
        )
