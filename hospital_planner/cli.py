"""Interfaz de línea de comandos (CLI) para simular Jornadas hospitalarias."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hospital_planner.expectimax import DurationVariationProbs, ExpectimaxPlanner
from hospital_planner.minimax import MinimaxPlanner
from hospital_planner.models import (
    BufferTarget,
    CostWeights,
    HospitalConfig,
    Patient,
    Scenario,
    SimulationResult,
)
from hospital_planner.planner import GreedyPlanner, Planner
from hospital_planner.scenarios import (
    SCENARIO_PROFILES,
    generate_scenario,
    load_scenario,
    save_scenario,
)
from hospital_planner.search import AStarPlanner, UCSPlanner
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


def _resolve_planner(args: argparse.Namespace) -> Planner:
    """Devuelve la instancia de planificador correspondiente a los argumentos de CLI."""
    policy: str = args.policy
    if policy == "greedy":
        return GreedyPlanner()
    if policy == "ucs":
        return UCSPlanner(horizon=args.horizon)
    if policy == "astar":
        return AStarPlanner(horizon=args.horizon)
    if policy == "expectimax":
        probs = (
            DurationVariationProbs(
                short=args.duration_probs[0],
                nominal=args.duration_probs[1],
                prolonged=args.duration_probs[2],
            )
            if args.duration_probs is not None
            else DurationVariationProbs()
        )
        return ExpectimaxPlanner(
            depth=args.depth,
            duration_probs=probs,
            arrival_prob_severity_3=args.arrival_prob_g3,
            arrival_prob_severity_2=args.arrival_prob_g2,
        )
    if policy == "minimax":
        return MinimaxPlanner(
            depth=args.depth,
            adversary_budget=args.adversary_budget,
            use_alpha_beta=not args.no_alpha_beta,
        )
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
        *(
            f"  Gravedad {sev}: {result.wait_ticks_by_severity[sev]} / "
            f"{result.mean_wait_by_severity[sev]:.2f} / "
            f"{result.max_wait_by_severity[sev]}"
            for sev in (3, 2, 1)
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


def _add_hospital_config_args(parser: argparse.ArgumentParser) -> None:
    """Añade las flags compartidas de configuración del hospital a un subparser."""
    parser.add_argument(
        "--operating-rooms",
        type=int,
        default=None,
        help="Número de Quirófanos disponibles (por defecto: 2).",
    )
    parser.add_argument(
        "--boxes",
        type=int,
        default=None,
        help="Número de Boxes disponibles (por defecto: 4).",
    )
    parser.add_argument(
        "--doctors",
        type=int,
        default=None,
        help="Número total de Doctores en el pool común (por defecto: 5).",
    )
    parser.add_argument(
        "--doctors-per-or",
        type=int,
        default=None,
        help="Número de Doctores requeridos por cada Quirófano activo (por defecto: 1).",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Duración de la Jornada en ticks (por defecto: 32).",
    )
    parser.add_argument(
        "--tick-minutes",
        type=int,
        default=None,
        help="Minutos por tick (por defecto: 15).",
    )
    parser.add_argument(
        "--buffer-or",
        type=int,
        default=None,
        help="Objetivo de Buffer de Quirófanos libres con Doctor (por defecto: 1).",
    )
    parser.add_argument(
        "--buffer-boxes",
        type=int,
        default=None,
        help="Objetivo de Buffer de Boxes libres con Doctor (por defecto: 1).",
    )
    parser.add_argument(
        "--wait-weights",
        type=float,
        nargs=3,
        metavar=("G3", "G2", "G1"),
        default=None,
        help="Pesos de espera por tick para Gravedad 3, 2 y 1 (por defecto: 50 10 1).",
    )
    parser.add_argument(
        "--buffer-penalties",
        type=float,
        nargs=2,
        metavar=("QUIROFANO", "BOX"),
        default=None,
        help="Penalización por tick sin Buffer de Quirófano y Box (por defecto: 8 3).",
    )
    parser.add_argument(
        "--closing-weights",
        type=float,
        nargs=3,
        metavar=("G3", "G2", "G1"),
        default=None,
        help="Penalización de cierre/horas extra para Gravedad 3, 2 y 1 (por defecto: 100 30 5).",
    )


def _build_config_from_args(
    args: argparse.Namespace,
    base: HospitalConfig | None = None,
) -> HospitalConfig:
    """Construye HospitalConfig combinando una base opcional con sobrescrituras de CLI."""
    ref = base if base is not None else HospitalConfig()
    wait_weights = args.wait_weights
    buffer_penalties = args.buffer_penalties
    closing_weights = args.closing_weights

    return HospitalConfig(
        operating_rooms=(
            ref.operating_rooms
            if args.operating_rooms is None
            else args.operating_rooms
        ),
        boxes=ref.boxes if args.boxes is None else args.boxes,
        doctors=ref.doctors if args.doctors is None else args.doctors,
        doctors_per_operating_room=(
            ref.doctors_per_operating_room
            if args.doctors_per_or is None
            else args.doctors_per_or
        ),
        doctors_per_box=ref.doctors_per_box,
        shift_ticks=ref.shift_ticks if args.ticks is None else args.ticks,
        tick_minutes=(
            ref.tick_minutes if args.tick_minutes is None else args.tick_minutes
        ),
        buffer_target=BufferTarget(
            min_free_operating_rooms=(
                ref.buffer_target.min_free_operating_rooms
                if args.buffer_or is None
                else args.buffer_or
            ),
            min_free_boxes=(
                ref.buffer_target.min_free_boxes
                if args.buffer_boxes is None
                else args.buffer_boxes
            ),
        ),
        cost_weights=CostWeights(
            wait_severity_3=(
                ref.cost_weights.wait_severity_3
                if wait_weights is None
                else wait_weights[0]
            ),
            wait_severity_2=(
                ref.cost_weights.wait_severity_2
                if wait_weights is None
                else wait_weights[1]
            ),
            wait_severity_1=(
                ref.cost_weights.wait_severity_1
                if wait_weights is None
                else wait_weights[2]
            ),
            buffer_operating_room_penalty=(
                ref.cost_weights.buffer_operating_room_penalty
                if buffer_penalties is None
                else buffer_penalties[0]
            ),
            buffer_box_penalty=(
                ref.cost_weights.buffer_box_penalty
                if buffer_penalties is None
                else buffer_penalties[1]
            ),
            closing_severity_3=(
                ref.cost_weights.closing_severity_3
                if closing_weights is None
                else closing_weights[0]
            ),
            closing_severity_2=(
                ref.cost_weights.closing_severity_2
                if closing_weights is None
                else closing_weights[1]
            ),
            closing_severity_1=(
                ref.cost_weights.closing_severity_1
                if closing_weights is None
                else closing_weights[2]
            ),
        ),
    )


def format_generated_summary(scenario: Scenario, output_path: str) -> str:
    """Formatea un resumen en español tras generar y guardar un escenario."""
    return (
        f"Escenario generado: {scenario.name} "
        f"(perfil={scenario.profile}, semilla={scenario.seed}, "
        f"Pacientes={len(scenario.patients)}, Jornada={scenario.config.shift_ticks} ticks) "
        f"-> {output_path}"
    )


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
        "--scenario",
        type=str,
        default=None,
        help="Ruta a un archivo de escenario (.json o .csv) a cargar.",
    )
    sim_parser.add_argument(
        "--policy",
        choices=["greedy", "ucs", "astar", "expectimax", "minimax"],
        default="greedy",
        help="Política planificadora a ejecutar (por defecto: greedy).",
    )
    sim_parser.add_argument(
        "--horizon",
        type=int,
        default=4,
        help="Horizonte deslizante en ticks para políticas de búsqueda (por defecto: 4).",
    )
    sim_parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Profundidad máxima de búsqueda para Expectimax y Minimax (por defecto: 2).",
    )
    sim_parser.add_argument(
        "--adversary-budget",
        type=int,
        default=1,
        help="Presupuesto máximo de eventos adversos en el horizonte para Minimax (por defecto: 1).",
    )
    sim_parser.add_argument(
        "--no-alpha-beta",
        action="store_true",
        default=False,
        help="Desactiva la poda Alfa-Beta en Minimax (por defecto: activada).",
    )
    sim_parser.add_argument(
        "--duration-probs",
        type=float,
        nargs=3,
        metavar=("CORTA", "NOMINAL", "PROLONGADA"),
        default=None,
        help="Probabilidades de duración corta, nominal y prolongada (por defecto: 0.20 0.60 0.20).",
    )
    sim_parser.add_argument(
        "--arrival-prob-g3",
        type=float,
        default=0.15,
        help="Probabilidad por tick de llegada imprevista de Gravedad 3 en Expectimax (por defecto: 0.15).",
    )
    sim_parser.add_argument(
        "--arrival-prob-g2",
        type=float,
        default=0.25,
        help="Probabilidad por tick de llegada imprevista de Gravedad 2 en Expectimax (por defecto: 0.25).",
    )
    _add_hospital_config_args(sim_parser)

    gen_parser = subparsers.add_parser(
        "generate",
        help="Genera un escenario sintético reproducible y lo guarda en JSON o CSV.",
    )
    gen_parser.add_argument(
        "--profile",
        choices=list(SCENARIO_PROFILES),
        default="normal",
        help="Perfil predefinido de llegadas (por defecto: normal).",
    )
    gen_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria para reproducibilidad (por defecto: 0).",
    )
    gen_parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Ruta de salida del escenario (.json o .csv).",
    )
    gen_parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Nombre opcional del escenario.",
    )
    _add_hospital_config_args(gen_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if args.scenario is not None:
            scenario = load_scenario(args.scenario)
            config = _build_config_from_args(args, base=scenario.config)
            patients: Sequence[Patient] = scenario.patients
        else:
            config = _build_config_from_args(args)
            patients = build_default_scenario()

        planner = _resolve_planner(args)
        result = run_simulation(config, patients, planner)
        print(format_simulation_summary(result))
        return 0

    if args.command == "generate":
        config = _build_config_from_args(args)
        scenario = generate_scenario(
            profile=args.profile,
            seed=args.seed,
            config=config,
            name=args.name,
        )
        saved_path = save_scenario(scenario, args.output)
        print(format_generated_summary(scenario, str(saved_path)))
        return 0

    parser.error(f"Subcomando no soportado: {args.command}")
    return 2
