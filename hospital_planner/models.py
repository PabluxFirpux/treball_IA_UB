"""Modelos de dominio y configuración del bloque quirúrgico y triaje de urgencias.

Todos los conceptos reflejan el lenguaje ubicuo definido en `GLOSSARY.md`:
Paciente, Hora de llegada, Gravedad (1–3), Quirófano, Box, Sala de espera,
Doctor, Buffer y Jornada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Severity = Literal[1, 2, 3]
ResourceKind = Literal["operating_room", "box"]
ScenarioProfile = Literal["normal", "alta_saturacion", "oleada_urgencias"]


@dataclass(frozen=True)
class CostWeights:
    """Pesos de la función de coste compartida por todas las políticas."""

    wait_severity_3: float = 50.0
    wait_severity_2: float = 10.0
    wait_severity_1: float = 1.0
    buffer_operating_room_penalty: float = 8.0
    buffer_box_penalty: float = 3.0
    closing_severity_3: float = 100.0
    closing_severity_2: float = 30.0
    closing_severity_1: float = 5.0

    def __post_init__(self) -> None:
        fields_to_check = (
            ("wait_severity_3", self.wait_severity_3),
            ("wait_severity_2", self.wait_severity_2),
            ("wait_severity_1", self.wait_severity_1),
            ("buffer_operating_room_penalty", self.buffer_operating_room_penalty),
            ("buffer_box_penalty", self.buffer_box_penalty),
            ("closing_severity_3", self.closing_severity_3),
            ("closing_severity_2", self.closing_severity_2),
            ("closing_severity_1", self.closing_severity_1),
        )
        for name, value in fields_to_check:
            if value < 0:
                raise ValueError(f"El peso '{name}' no puede ser negativo: {value}")

    def wait_weight(self, severity: Severity) -> float:
        """Devuelve la penalización por tick de espera según la Gravedad."""
        return {
            3: self.wait_severity_3,
            2: self.wait_severity_2,
            1: self.wait_severity_1,
        }[severity]

    def closing_weight(self, severity: Severity) -> float:
        """Devuelve la penalización de cierre/horas extra según la Gravedad."""
        return {
            3: self.closing_severity_3,
            2: self.closing_severity_2,
            1: self.closing_severity_1,
        }[severity]


@dataclass(frozen=True)
class BufferTarget:
    """Objetivo blando de Buffer en Quirófanos y Boxes libres con Doctor."""

    min_free_operating_rooms: int = 1
    min_free_boxes: int = 1

    def __post_init__(self) -> None:
        if self.min_free_operating_rooms < 0:
            raise ValueError("min_free_operating_rooms no puede ser negativo")
        if self.min_free_boxes < 0:
            raise ValueError("min_free_boxes no puede ser negativo")


@dataclass(frozen=True)
class HospitalConfig:
    """Configuración parametrizable de recursos, Jornada, Buffer y pesos."""

    operating_rooms: int = 2
    boxes: int = 4
    doctors: int = 5
    doctors_per_operating_room: int = 1
    doctors_per_box: int = 1
    shift_ticks: int = 32
    tick_minutes: int = 15
    buffer_target: BufferTarget = field(default_factory=BufferTarget)
    cost_weights: CostWeights = field(default_factory=CostWeights)

    def __post_init__(self) -> None:
        if self.operating_rooms < 0:
            raise ValueError("operating_rooms no puede ser negativo")
        if self.boxes < 0:
            raise ValueError("boxes no puede ser negativo")
        if self.doctors < 0:
            raise ValueError("doctors no puede ser negativo")
        if self.doctors_per_operating_room < 1:
            raise ValueError("doctors_per_operating_room debe ser >= 1")
        if self.doctors_per_box < 1:
            raise ValueError("doctors_per_box debe ser >= 1")
        if self.shift_ticks < 1:
            raise ValueError("shift_ticks debe ser >= 1")
        if self.tick_minutes < 1:
            raise ValueError("tick_minutes debe ser >= 1")


@dataclass(frozen=True)
class Patient:
    """Paciente que llega durante la Jornada con Gravedad 1–3 y duraciones."""

    patient_id: str
    arrival_tick: int
    severity: Severity
    nominal_duration: int
    actual_duration: int | None = None

    def __post_init__(self) -> None:
        if not self.patient_id or not self.patient_id.strip():
            raise ValueError("patient_id no puede estar vacío")
        if self.arrival_tick < 0:
            raise ValueError("arrival_tick debe ser >= 0")
        if self.severity not in (1, 2, 3):
            raise ValueError(f"La Gravedad debe ser 1, 2 o 3; recibido {self.severity}")
        if self.nominal_duration < 1:
            raise ValueError("nominal_duration debe ser >= 1")
        if self.actual_duration is not None and self.actual_duration < 1:
            raise ValueError("actual_duration debe ser >= 1")

    @property
    def effective_actual_duration(self) -> int:
        """Devuelve la duración real efectiva (por defecto igual a la nominal)."""
        return (
            self.nominal_duration
            if self.actual_duration is None
            else self.actual_duration
        )


@dataclass(frozen=True)
class Action:
    """Decisión de admisión en un tick por nivel de Gravedad."""

    admit_severity_3: int = 0
    admit_severity_2: int = 0
    admit_severity_1: int = 0

    def __post_init__(self) -> None:
        if (
            self.admit_severity_3 < 0
            or self.admit_severity_2 < 0
            or self.admit_severity_1 < 0
        ):
            raise ValueError("Las admisiones de una acción no pueden ser negativas")


@dataclass(frozen=True)
class HospitalState:
    """Estado canónico observable por el planificador en un tick de la Jornada.

    Los tiempos restantes de Quirófanos y Boxes se almacenan ordenados para
    eliminar simetrías entre Quirófanos o Boxes idénticos y nunca exponen
    duraciones reales ocultas.
    """

    tick: int
    operating_room_remaining: tuple[int, ...]
    box_remaining: tuple[int, ...]
    waiting_severity_3: int
    waiting_severity_2: int
    waiting_severity_1: int

    @property
    def busy_operating_rooms(self) -> int:
        """Número de Quirófanos actualmente ocupados."""
        return len(self.operating_room_remaining)

    @property
    def busy_boxes(self) -> int:
        """Número de Boxes actualmente ocupados."""
        return len(self.box_remaining)

    def free_operating_rooms(self, config: HospitalConfig) -> int:
        """Número de Quirófanos libres."""
        return config.operating_rooms - self.busy_operating_rooms

    def free_boxes(self, config: HospitalConfig) -> int:
        """Número de Boxes libres."""
        return config.boxes - self.busy_boxes

    def used_doctors(self, config: HospitalConfig) -> int:
        """Número total de Doctores actualmente ocupados."""
        return (
            self.busy_operating_rooms * config.doctors_per_operating_room
            + self.busy_boxes * config.doctors_per_box
        )

    def free_doctors(self, config: HospitalConfig) -> int:
        """Número de Doctores libres en el pool común."""
        return config.doctors - self.used_doctors(config)

    @property
    def waiting_counts(self) -> dict[Severity, int]:
        """Conteo de Pacientes en Sala de espera por Gravedad."""
        return {
            3: self.waiting_severity_3,
            2: self.waiting_severity_2,
            1: self.waiting_severity_1,
        }

    def canonical_key(
        self,
    ) -> tuple[int, tuple[int, ...], tuple[int, ...], int, int, int]:
        """Clave canónica inmutable para detección de estados equivalentes."""
        return (
            self.tick,
            tuple(sorted(self.operating_room_remaining)),
            tuple(sorted(self.box_remaining)),
            self.waiting_severity_3,
            self.waiting_severity_2,
            self.waiting_severity_1,
        )


@dataclass(frozen=True)
class AssignmentRecord:
    """Registro de una asignación ejecutada (útil para métricas y Gantt)."""

    patient_id: str
    severity: Severity
    resource_kind: ResourceKind
    resource_index: int
    doctors_used: int
    arrival_tick: int
    start_tick: int
    end_tick: int
    wait_ticks: int
    nominal_duration: int
    actual_duration: int
    completed_within_shift: bool


@dataclass(frozen=True)
class TickSnapshot:
    """Instantánea observable de ocupación, colas y costes en un tick."""

    tick: int
    busy_operating_rooms: int
    busy_boxes: int
    used_doctors: int
    waiting_by_severity: dict[Severity, int]
    buffer_operating_room_violated: bool
    buffer_box_violated: bool
    step_waiting_cost: float
    step_buffer_cost: float


@dataclass(frozen=True)
class CostBreakdown:
    """Desglose completo del coste acumulado de una Jornada."""

    waiting_cost_by_severity: dict[Severity, float]
    total_waiting_cost: float
    buffer_operating_room_cost: float
    buffer_box_cost: float
    total_buffer_cost: float
    unattended_closing_cost: float
    overtime_closing_cost: float
    total_closing_cost: float
    total_cost: float


@dataclass(frozen=True)
class SimulationResult:
    """Resultado completo de simular una Jornada con una política planificadora."""

    policy_name: str
    config: HospitalConfig
    assignments: tuple[AssignmentRecord, ...]
    unattended_patient_ids: tuple[str, ...]
    overtime_patient_ids: tuple[str, ...]
    snapshots: tuple[TickSnapshot, ...]
    wait_ticks_by_severity: dict[Severity, int]
    max_wait_by_severity: dict[Severity, int]
    mean_wait_by_severity: dict[Severity, float]
    buffer_operating_room_violations: int
    buffer_box_violations: int
    cost_breakdown: CostBreakdown

    @property
    def total_cost(self) -> float:
        """Coste total acumulado de la Jornada."""
        return self.cost_breakdown.total_cost


@dataclass(frozen=True)
class Scenario:
    """Escenario completo de simulación con Pacientes, configuración y metadatos."""

    name: str
    config: HospitalConfig
    patients: tuple[Patient, ...]
    profile: ScenarioProfile | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("El nombre del escenario no puede estar vacío")
        seen_ids: set[str] = set()
        for patient in self.patients:
            if patient.patient_id in seen_ids:
                raise ValueError(
                    f"Identificador de Paciente duplicado en el escenario: {patient.patient_id}"
                )
            seen_ids.add(patient.patient_id)
