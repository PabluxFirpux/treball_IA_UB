"""Interfaz de línea de comandos (CLI) para simular Jornadas hospitalarias."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hospital_planner.models import (
    BufferTarget,
    CostWeights,
    HospitalConfig,
    Patient,
    SimulationResult,
)
from hospital_planner.planner import GreedyPlanner, Planner
from hospital_planner.simulator import run_simulation


def build_default_scenario() -> list[Patient]:
    """Construye un escenario de demostración con Pacientes de Gravedad 1, 2 y 3."""
    return [
        Patient("P01", arrival_tick=0, severity=1, nominal_duration=3, actual_duration=3),
        Patient("P02", arrival_tick=0, severity=2, nominal_duration=2, actual_duration=2),
        Patient("P03", arrival_tick=1, severity=3, nominal_duration=4, actual_duration=4),
        Patient("P04", arrival_tick=2, severity=1, nominal_duration=2, actual_duration=3),
        Patient("P05", arrival_tick=3, severity=2, nominal_duration=3, actual_duration=3),
        Patient("P06", arrival_tick=4, severity=3, nominal_duration=3, actual_duration=4),
        Patient("P07", arrival_tick=5, severity=1, nominal_duration=2, actual_duration=2),
        Patient("P08", arrival_tick=6, severity=2, nominal_duration=2, actual_duration=2),
        Patient("P09", arrival_tick=8, severity=3, nominal_duration=3, actual_duration=3),
        Patient("P10", arrival_tick=9, severity=1, nominal_duration=2, actual_duration=2),
    ]


def _resolve_planner(policy: str) -> Planner:
    """Devuelve la instancia de planificador correspondiente al nombre dado."""
    if policy == "greedy":
        return GreedyPlanner()
    raise ValueError(f"Política desconocida: {policy}")


def format_simulation_summary(result: SimulationResult) -> str:
    """Formatea un resumen legible en español de los resultados de la Jornada."""
    cfg = result.config
    cb = result.cost_breakdown
    lines = [
        "=== Resumen de simulación ===",
        f"Política: {result.policy_name}",
        (
            f"Recursos: Quirófanos: {cfg.operating_rooms} | "
            f"Boxes: {cfg.boxes} | Doctores: {cfg.doctors} "
            f"(Doctores/Quirófano: {cfg.doctors_per_operating_room})"
        ),
        (
            f"Jornada: {cfg.shift_ticks} ticks "
            f"({cfg.shift_ticks * cfg.tick_minutes} min, "
            f"{cfg.tick_minutes} min/tick)"
        ),
        (
            f"Objetivo de Buffer: Quirófanos libres >= "
            f"{cfg.buffer_target.min_free_operating_rooms} | "
            f"Boxes libres >= {cfg.buffer_target.min_free_boxes}"
        ),
        (
            f"Pacientes asignados: {len(result.assignments)} | "
            f"No atendidos: {len(result.unattended_patient_ids)} | "
            f"En horas extra: {len(result.overtime_patient_ids)}"
        ),
        "Esperas por Gravedad (ticks acumulados / media / máxima):",
        (
            f"  Gravedad 3: {result.wait_ticks_by_severity[3]} / "
            f"{result.mean_wait_by_severity[3]:.2f} / "
            f"{result.max_wait_by_severity[3]}"
        ),
        (
            f"  Gravedad 2: {result.wait_ticks_by_severity[2]} / "
            f"{result.mean_wait_by_severity[2]:.2f} / "
            f"{result.max_wait_by_severity[2]}"
        ),
        (
            f"  Gravedad 1: {result.wait_ticks_by_severity[1]} / "
            f"{result.mean_wait_by_severity[1]:.2f} / "
            f"{result.max_wait_by_severity[1]}"
        ),
        (
            f"Violaciones de Buffer: Quirófano={result.buffer_operating_room_violations} | "
            f"Box={result.buffer_box_violations}"
        ),
        "Desglose de coste:",
        f"  Coste de espera: {cb.total_waiting_cost:.2f}",
        (
            f"  Coste de Buffer: {cb.total_buffer_cost:.2f} "
            f"(Quirófano={cb.buffer_operating_room_cost:.2f}, "
            f"Box={cb.buffer_box_cost:.2f})"
        ),
        (
            f"  Coste de cierre/horas extra: {cb.total_closing_cost:.2f} "
            f"(no atendidos={cb.unattended_closing_cost:.2f}, "
            f"horas extra={cb.overtime_closing_cost:.2f})"
        ),
        f"Coste total: {cb.total_cost:.2f}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de la CLI."""
    parser = argparse.ArgumentParser(
        prog="hospital_planner",
        description="Planificador y simulador de bloque quirúrgico y triaje de urgencias.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sim_parser = subparsers.add_parser(
        "simulate",
        help="Ejecuta una simulación de Jornada y muestra el resumen en español.",
    )
    sim_parser.add_argument(
        "--policy",
        choices=["greedy"],
        default="greedy",
        help="Política planificadora a ejecutar (por defecto: greedy).",
    )
    sim_parser.add_argument(
        "--operating-rooms",
        type=int,
        default=2,
        help="Número de Quirófanos disponibles (por defecto: 2).",
    )
    sim_parser.add_argument(
        "--boxes",
        type=int,
        default=4,
        help="Número de Boxes disponibles (por defecto: 4).",
    )
    sim_parser.add_argument(
        "--doctors",
        type=int,
        default=5,
        help="Número total de Doctores en el pool común (por defecto: 5).",
    )
    sim_parser.add_argument(
        "--doctors-per-or",
        type=int,
        default=1,
        help="Número de Doctores requeridos por cada Quirófano activo (por defecto: 1).",
    )
    sim_parser.add_argument(
        "--ticks",
        type=int,
        default=32,
        help="Duración de la Jornada en ticks (por defecto: 32).",
    )
    sim_parser.add_argument(
        "--tick-minutes",
        type=int,
        default=15,
        help="Minutos por tick (por defecto: 15).",
    )
    sim_parser.add_argument(
        "--buffer-or",
        type=int,
        default=1,
        help="Objetivo de Buffer de Quirófanos libres con Doctor (por defecto: 1).",
    )
    sim_parser.add_argument(
        "--buffer-boxes",
        type=int,
        default=1,
        help="Objetivo de Buffer de Boxes libres con Doctor (por defecto: 1).",
    )
    sim_parser.add_argument(
        "--wait-weights",
        type=float,
        nargs=3,
        metavar=("G3", "G2", "G1"),
        default=[50.0, 10.0, 1.0],
        help="Pesos de espera por tick para Gravedad 3, 2 y 1 (por defecto: 50 10 1).",
    )
    sim_parser.add_argument(
        "--buffer-penalties",
        type=float,
        nargs=2,
        metavar=("OR", "BOX"),
        default=[8.0, 3.0],
        help="Penalización por tick sin Buffer de Quirófano y Box (por defecto: 8 3).",
    )
    sim_parser.add_argument(
        "--closing-weights",
        type=float,
        nargs=3,
        metavar=("G3", "G2", "G1"),
        default=[100.0, 30.0, 5.0],
        help="Penalización de cierre/horas extra para Gravedad 3, 2 y 1 (por defecto: 100 30 5).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "simulate":
        config = HospitalConfig(
            operating_rooms=args.operating_rooms,
            boxes=args.boxes,
            doctors=args.doctors,
            doctors_per_operating_room=args.doctors_per_or,
            shift_ticks=args.ticks,
            tick_minutes=args.tick_minutes,
            buffer_target=BufferTarget(
                min_free_operating_rooms=args.buffer_or,
                min_free_boxes=args.buffer_boxes,
            ),
            cost_weights=CostWeights(
                wait_severity_3=args.wait_weights[0],
                wait_severity_2=args.wait_weights[1],
                wait_severity_1=args.wait_weights[2],
                buffer_operating_room_penalty=args.buffer_penalties[0],
                buffer_box_penalty=args.buffer_penalties[1],
                closing_severity_3=args.closing_weights[0],
                closing_severity_2=args.closing_weights[1],
                closing_severity_1=args.closing_weights[2],
            ),
        )
        planner = _resolve_planner(args.policy)
        patients = build_default_scenario()
        result = run_simulation(config, patients, planner)
        print(format_simulation_summary(result))
        return 0

    parser.error(f"Subcomando no soportado: {args.command}")
    return 2
