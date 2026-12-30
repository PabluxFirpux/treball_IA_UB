"""Suite de benchmarks y agregación estadística para políticas de planificación.

Ejecuta de forma reproducible las políticas disponibles (**Greedy**, **UCS**,
**A***, **Expectimax** y **Minimax** con poda Alfa-Beta) sobre múltiples
perfiles/escenarios y semillas, recopila métricas por ejecución y agrega media
y desviación estándar con `numpy`.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
import time
from typing import Literal

import numpy as np

from hospital_planner.expectimax import DurationVariationProbs, ExpectimaxPlanner
from hospital_planner.minimax import MinimaxPlanner
from hospital_planner.models import (
    HospitalConfig,
    Scenario,
    ScenarioProfile,
    SimulationResult,
)
from hospital_planner.planner import GreedyPlanner, Planner
from hospital_planner.scenarios import generate_scenario
from hospital_planner.search import AStarPlanner, UCSPlanner
from hospital_planner.simulator import run_simulation

PolicyName = Literal["greedy", "ucs", "astar", "expectimax", "minimax"]

DEFAULT_BENCHMARK_POLICIES: tuple[PolicyName, ...] = (
    "greedy",
    "ucs",
    "astar",
    "expectimax",
    "minimax",
)


@dataclass(frozen=True)
class PlannerOptions:
    """Parámetros compartidos de configuración para instanciar planificadores."""

    horizon: int = 4
    depth: int = 2
    adversary_budget: int = 1
    use_alpha_beta: bool = True
    duration_probs: DurationVariationProbs = field(
        default_factory=DurationVariationProbs
    )
    arrival_prob_severity_3: float = 0.15
    arrival_prob_severity_2: float = 0.25


def create_planner(
    policy: PolicyName,
    options: PlannerOptions | None = None,
) -> Planner:
    """Construye una instancia fresca de la política indicada con sus opciones."""
    opts = options if options is not None else PlannerOptions()
    if policy == "greedy":
        return GreedyPlanner()
    if policy == "ucs":
        return UCSPlanner(horizon=opts.horizon)
    if policy == "astar":
        return AStarPlanner(horizon=opts.horizon)
    if policy == "expectimax":
        return ExpectimaxPlanner(
            depth=opts.depth,
            duration_probs=opts.duration_probs,
            arrival_prob_severity_3=opts.arrival_prob_severity_3,
            arrival_prob_severity_2=opts.arrival_prob_severity_2,
        )
    if policy == "minimax":
        return MinimaxPlanner(
            depth=opts.depth,
            adversary_budget=opts.adversary_budget,
            use_alpha_beta=opts.use_alpha_beta,
        )
    raise ValueError(f"Política desconocida: {policy}")


@dataclass(frozen=True)
class BenchmarkRunMetrics:
    """Métricas detalladas de una ejecución individual (escenario × semilla × política)."""

    scenario_name: str
    profile: str
    seed: int | None
    policy: PolicyName
    total_cost: float
    waiting_cost: float
    buffer_cost: float
    closing_cost: float
    mean_wait_severity_3: float
    mean_wait_severity_2: float
    mean_wait_severity_1: float
    max_wait_severity_3: int
    max_wait_severity_2: int
    max_wait_severity_1: int
    operating_room_occupancy: float
    box_occupancy: float
    doctor_occupancy: float
    buffer_operating_room_violations: int
    buffer_box_violations: int
    nodes_expanded: int
    alpha_beta_prunes: int
    compute_time_seconds: float
    assigned_patients: int
    unattended_patients: int
    overtime_patients: int


@dataclass(frozen=True)
class AggregatedPolicyMetrics:
    """Estadísticas agregadas (media y desviación estándar con `numpy`) por perfil y política."""

    profile: str
    policy: PolicyName
    num_runs: int
    total_cost_mean: float
    total_cost_std: float
    waiting_cost_mean: float
    waiting_cost_std: float
    buffer_cost_mean: float
    buffer_cost_std: float
    closing_cost_mean: float
    closing_cost_std: float
    mean_wait_severity_3_mean: float
    mean_wait_severity_3_std: float
    mean_wait_severity_2_mean: float
    mean_wait_severity_2_std: float
    mean_wait_severity_1_mean: float
    mean_wait_severity_1_std: float
    max_wait_severity_3_mean: float
    max_wait_severity_3_std: float
    max_wait_severity_2_mean: float
    max_wait_severity_2_std: float
    max_wait_severity_1_mean: float
    max_wait_severity_1_std: float
    operating_room_occupancy_mean: float
    operating_room_occupancy_std: float
    box_occupancy_mean: float
    box_occupancy_std: float
    doctor_occupancy_mean: float
    doctor_occupancy_std: float
    buffer_operating_room_violations_mean: float
    buffer_operating_room_violations_std: float
    buffer_box_violations_mean: float
    buffer_box_violations_std: float
    nodes_expanded_mean: float
    nodes_expanded_std: float
    alpha_beta_prunes_mean: float
    alpha_beta_prunes_std: float
    compute_time_seconds_mean: float
    compute_time_seconds_std: float


@dataclass(frozen=True)
class RepresentativeRun:
    """Simulación representativa de una política para generación de diagramas de Gantt."""

    profile: str
    seed: int | None
    result: SimulationResult


@dataclass(frozen=True)
class BenchmarkReport:
    """Resultado completo de una campaña experimental de benchmarks."""

    config: HospitalConfig
    profiles: tuple[str, ...]
    seeds: tuple[int | None, ...]
    policies: tuple[PolicyName, ...]
    runs: tuple[BenchmarkRunMetrics, ...]
    aggregated: tuple[AggregatedPolicyMetrics, ...]
    representative_results: dict[PolicyName, SimulationResult]
    representative_by_profile: dict[tuple[str, PolicyName], RepresentativeRun] = field(
        default_factory=dict
    )


def _extract_search_metrics(planner: Planner) -> tuple[int, int]:
    """Extrae `(nodos_expandidos_o_evaluados, podas_alfa_beta)` del planificador."""
    if isinstance(planner, (UCSPlanner, AStarPlanner)):
        return planner.total_nodes_expanded, 0
    if isinstance(planner, ExpectimaxPlanner):
        return planner.total_nodes_evaluated, 0
    if isinstance(planner, MinimaxPlanner):
        return planner.total_nodes_evaluated, planner.total_alpha_beta_prunes
    return 0, 0


def _compute_occupancies(result: SimulationResult) -> tuple[float, float, float]:
    """Calcula la ocupación media en `[0, 1]` de Quirófanos, Boxes y Doctores."""
    cfg = result.config
    ticks = len(result.snapshots)
    if ticks == 0:
        return 0.0, 0.0, 0.0

    or_occ = (
        float(np.mean([s.busy_operating_rooms for s in result.snapshots]))
        / cfg.operating_rooms
        if cfg.operating_rooms > 0
        else 0.0
    )
    box_occ = (
        float(np.mean([s.busy_boxes for s in result.snapshots])) / cfg.boxes
        if cfg.boxes > 0
        else 0.0
    )
    doc_occ = (
        float(np.mean([s.used_doctors for s in result.snapshots])) / cfg.doctors
        if cfg.doctors > 0
        else 0.0
    )
    return or_occ, box_occ, doc_occ


def _mean_std(values: Sequence[float | int]) -> tuple[float, float]:
    """Devuelve `(media, desviación_estándar)` calculadas con `numpy`."""
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def _aggregate_runs(
    runs: Sequence[BenchmarkRunMetrics],
    profiles: Sequence[str],
    policies: Sequence[PolicyName],
) -> tuple[AggregatedPolicyMetrics, ...]:
    """Agrega las métricas por combinación `(perfil, política)` usando `numpy`."""
    aggregated: list[AggregatedPolicyMetrics] = []
    for profile in profiles:
        for policy in policies:
            group = [r for r in runs if r.profile == profile and r.policy == policy]
            if not group:
                continue
            total_mean, total_std = _mean_std([r.total_cost for r in group])
            wait_mean, wait_std = _mean_std([r.waiting_cost for r in group])
            buf_mean, buf_std = _mean_std([r.buffer_cost for r in group])
            close_mean, close_std = _mean_std([r.closing_cost for r in group])
            mw3_m, mw3_s = _mean_std([r.mean_wait_severity_3 for r in group])
            mw2_m, mw2_s = _mean_std([r.mean_wait_severity_2 for r in group])
            mw1_m, mw1_s = _mean_std([r.mean_wait_severity_1 for r in group])
            xw3_m, xw3_s = _mean_std([r.max_wait_severity_3 for r in group])
            xw2_m, xw2_s = _mean_std([r.max_wait_severity_2 for r in group])
            xw1_m, xw1_s = _mean_std([r.max_wait_severity_1 for r in group])
            or_m, or_s = _mean_std([r.operating_room_occupancy for r in group])
            box_m, box_s = _mean_std([r.box_occupancy for r in group])
            doc_m, doc_s = _mean_std([r.doctor_occupancy for r in group])
            bor_m, bor_s = _mean_std([r.buffer_operating_room_violations for r in group])
            bbox_m, bbox_s = _mean_std([r.buffer_box_violations for r in group])
            nodes_m, nodes_s = _mean_std([r.nodes_expanded for r in group])
            prunes_m, prunes_s = _mean_std([r.alpha_beta_prunes for r in group])
            time_m, time_s = _mean_std([r.compute_time_seconds for r in group])

            aggregated.append(
                AggregatedPolicyMetrics(
                    profile=profile,
                    policy=policy,
                    num_runs=len(group),
                    total_cost_mean=total_mean,
                    total_cost_std=total_std,
                    waiting_cost_mean=wait_mean,
                    waiting_cost_std=wait_std,
                    buffer_cost_mean=buf_mean,
                    buffer_cost_std=buf_std,
                    closing_cost_mean=close_mean,
                    closing_cost_std=close_std,
                    mean_wait_severity_3_mean=mw3_m,
                    mean_wait_severity_3_std=mw3_s,
                    mean_wait_severity_2_mean=mw2_m,
                    mean_wait_severity_2_std=mw2_s,
                    mean_wait_severity_1_mean=mw1_m,
                    mean_wait_severity_1_std=mw1_s,
                    max_wait_severity_3_mean=xw3_m,
                    max_wait_severity_3_std=xw3_s,
                    max_wait_severity_2_mean=xw2_m,
                    max_wait_severity_2_std=xw2_s,
                    max_wait_severity_1_mean=xw1_m,
                    max_wait_severity_1_std=xw1_s,
                    operating_room_occupancy_mean=or_m,
                    operating_room_occupancy_std=or_s,
                    box_occupancy_mean=box_m,
                    box_occupancy_std=box_s,
                    doctor_occupancy_mean=doc_m,
                    doctor_occupancy_std=doc_s,
                    buffer_operating_room_violations_mean=bor_m,
                    buffer_operating_room_violations_std=bor_s,
                    buffer_box_violations_mean=bbox_m,
                    buffer_box_violations_std=bbox_s,
                    nodes_expanded_mean=nodes_m,
                    nodes_expanded_std=nodes_s,
                    alpha_beta_prunes_mean=prunes_m,
                    alpha_beta_prunes_std=prunes_s,
                    compute_time_seconds_mean=time_m,
                    compute_time_seconds_std=time_s,
                )
            )
    return tuple(aggregated)


def run_benchmark(
    *,
    profiles: Sequence[ScenarioProfile] = ("normal",),
    seeds: Sequence[int] = (0,),
    policies: Sequence[PolicyName] = DEFAULT_BENCHMARK_POLICIES,
    config: HospitalConfig | None = None,
    scenarios: Sequence[Scenario] | None = None,
    planner_options: PlannerOptions | None = None,
    horizon: int | None = None,
    depth: int | None = None,
    adversary_budget: int | None = None,
    use_alpha_beta: bool | None = None,
    duration_probs: DurationVariationProbs | None = None,
    arrival_prob_severity_3: float | None = None,
    arrival_prob_severity_2: float | None = None,
) -> BenchmarkReport:
    """Ejecuta una comparativa experimental multi-política y multi-semilla.

    Si se proporciona `scenarios`, se ejecutan directamente esos escenarios
    (ignorando `profiles` y `seeds`). En caso contrario, se generan escenarios
    sintéticos reproducibles para cada combinación única `(perfil, semilla)`.
    """
    if not policies:
        raise ValueError("Debe seleccionarse al menos una política para el benchmark")

    base_opts = planner_options if planner_options is not None else PlannerOptions()
    effective_opts = PlannerOptions(
        horizon=base_opts.horizon if horizon is None else horizon,
        depth=base_opts.depth if depth is None else depth,
        adversary_budget=(
            base_opts.adversary_budget
            if adversary_budget is None
            else adversary_budget
        ),
        use_alpha_beta=(
            base_opts.use_alpha_beta if use_alpha_beta is None else use_alpha_beta
        ),
        duration_probs=(
            base_opts.duration_probs if duration_probs is None else duration_probs
        ),
        arrival_prob_severity_3=(
            base_opts.arrival_prob_severity_3
            if arrival_prob_severity_3 is None
            else arrival_prob_severity_3
        ),
        arrival_prob_severity_2=(
            base_opts.arrival_prob_severity_2
            if arrival_prob_severity_2 is None
            else arrival_prob_severity_2
        ),
    )

    scenario_list: list[tuple[str, Scenario]] = []
    if scenarios is not None:
        if not scenarios:
            raise ValueError("`scenarios` no puede estar vacío")
        for sc in scenarios:
            label = sc.profile if sc.profile is not None else sc.name
            scenario_list.append((label, sc))
        effective_config = config if config is not None else scenarios[0].config
        profile_labels = tuple(dict.fromkeys(label for label, _ in scenario_list))
        seed_labels: tuple[int | None, ...] = tuple(
            dict.fromkeys(sc.seed for _, sc in scenario_list)
        )
    else:
        if not profiles:
            raise ValueError("Debe seleccionarse al menos un perfil para el benchmark")
        if not seeds:
            raise ValueError("Debe proporcionarse al menos una semilla para el benchmark")
        effective_config = config if config is not None else HospitalConfig()
        unique_profiles = tuple(dict.fromkeys(profiles))
        unique_seeds = tuple(dict.fromkeys(seeds))
        for profile in unique_profiles:
            for seed in unique_seeds:
                sc = generate_scenario(
                    profile=profile,
                    seed=seed,
                    config=effective_config,
                )
                scenario_list.append((profile, sc))
        profile_labels = unique_profiles
        seed_labels = unique_seeds

    policy_tuple = tuple(dict.fromkeys(policies))
    runs: list[BenchmarkRunMetrics] = []
    representative_results: dict[PolicyName, SimulationResult] = {}
    representative_by_profile: dict[tuple[str, PolicyName], RepresentativeRun] = {}

    for profile_label, scenario in scenario_list:
        run_config = config if config is not None else scenario.config
        for policy in policy_tuple:
            planner = create_planner(policy, effective_opts)
            t0 = time.perf_counter()
            sim_result = run_simulation(run_config, scenario.patients, planner)
            elapsed = time.perf_counter() - t0

            if policy not in representative_results:
                representative_results[policy] = sim_result
            if (profile_label, policy) not in representative_by_profile:
                representative_by_profile[(profile_label, policy)] = RepresentativeRun(
                    profile=profile_label,
                    seed=scenario.seed,
                    result=sim_result,
                )

            nodes, prunes = _extract_search_metrics(planner)
            or_occ, box_occ, doc_occ = _compute_occupancies(sim_result)
            cb = sim_result.cost_breakdown

            runs.append(
                BenchmarkRunMetrics(
                    scenario_name=scenario.name,
                    profile=profile_label,
                    seed=scenario.seed,
                    policy=policy,
                    total_cost=cb.total_cost,
                    waiting_cost=cb.total_waiting_cost,
                    buffer_cost=cb.total_buffer_cost,
                    closing_cost=cb.total_closing_cost,
                    mean_wait_severity_3=sim_result.mean_wait_by_severity[3],
                    mean_wait_severity_2=sim_result.mean_wait_by_severity[2],
                    mean_wait_severity_1=sim_result.mean_wait_by_severity[1],
                    max_wait_severity_3=sim_result.max_wait_by_severity[3],
                    max_wait_severity_2=sim_result.max_wait_by_severity[2],
                    max_wait_severity_1=sim_result.max_wait_by_severity[1],
                    operating_room_occupancy=or_occ,
                    box_occupancy=box_occ,
                    doctor_occupancy=doc_occ,
                    buffer_operating_room_violations=sim_result.buffer_operating_room_violations,
                    buffer_box_violations=sim_result.buffer_box_violations,
                    nodes_expanded=nodes,
                    alpha_beta_prunes=prunes,
                    compute_time_seconds=elapsed,
                    assigned_patients=len(sim_result.assignments),
                    unattended_patients=len(sim_result.unattended_patient_ids),
                    overtime_patients=len(sim_result.overtime_patient_ids),
                )
            )

    aggregated = _aggregate_runs(runs, profile_labels, policy_tuple)
    return BenchmarkReport(
        config=effective_config,
        profiles=profile_labels,
        seeds=seed_labels,
        policies=policy_tuple,
        runs=tuple(runs),
        aggregated=aggregated,
        representative_results=representative_results,
        representative_by_profile=representative_by_profile,
    )


def export_benchmark_results(
    report: BenchmarkReport,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Exporta las métricas por ejecución y agregadas del benchmark a CSV y JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs_csv = out / "runs.csv"
    run_fieldnames = [f.name for f in fields(BenchmarkRunMetrics)]
    with runs_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=run_fieldnames)
        writer.writeheader()
        for run in report.runs:
            writer.writerow(asdict(run))

    summary_csv = out / "summary.csv"
    agg_fieldnames = [f.name for f in fields(AggregatedPolicyMetrics)]
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=agg_fieldnames)
        writer.writeheader()
        for agg in report.aggregated:
            writer.writerow(asdict(agg))

    json_path = out / "benchmark_results.json"
    payload = {
        "config": asdict(report.config),
        "profiles": list(report.profiles),
        "seeds": list(report.seeds),
        "policies": list(report.policies),
        "runs": [asdict(run) for run in report.runs],
        "aggregated": [asdict(agg) for agg in report.aggregated],
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "runs_csv": runs_csv,
        "summary_csv": summary_csv,
        "json": json_path,
    }
