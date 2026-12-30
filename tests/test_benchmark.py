"""Tests para la suite de benchmarks, exportación CSV/JSON y gráficas matplotlib."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from hospital_planner.benchmark import (
    DEFAULT_BENCHMARK_POLICIES,
    BenchmarkReport,
    export_benchmark_results,
    run_benchmark,
)
from hospital_planner.charts import generate_benchmark_charts, plot_gantt
from hospital_planner.models import HospitalConfig
from hospital_planner.planner import GreedyPlanner
from hospital_planner.simulator import run_simulation

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_run_benchmark_collects_all_policies_and_aggregates_stats() -> None:
    config = HospitalConfig(
        operating_rooms=1,
        boxes=2,
        doctors=3,
        shift_ticks=8,
    )

    report = run_benchmark(
        profiles=("normal",),
        seeds=(0, 1),
        policies=DEFAULT_BENCHMARK_POLICIES,
        config=config,
        horizon=2,
        depth=1,
        adversary_budget=1,
    )

    assert isinstance(report, BenchmarkReport)
    assert len(report.runs) == 10  # 1 perfil x 2 semillas x 5 políticas
    assert len(report.aggregated) == 5  # 1 perfil x 5 políticas
    assert set(report.representative_results.keys()) == set(DEFAULT_BENCHMARK_POLICIES)

    for run in report.runs:
        assert run.profile == "normal"
        assert run.seed in (0, 1)
        assert math.isclose(
            run.total_cost,
            run.waiting_cost + run.buffer_cost + run.closing_cost,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        assert 0.0 <= run.operating_room_occupancy <= 1.0
        assert 0.0 <= run.box_occupancy <= 1.0
        assert 0.0 <= run.doctor_occupancy <= 1.0
        assert run.compute_time_seconds >= 0.0
        assert run.buffer_operating_room_violations >= 0
        assert run.buffer_box_violations >= 0
        if run.policy == "greedy":
            assert run.nodes_expanded == 0
            assert run.alpha_beta_prunes == 0
        else:
            assert run.nodes_expanded >= 1
            assert run.alpha_beta_prunes >= 0

    # Verificar agregación exacta (media y desviación estándar poblacional) sobre 2 semillas
    greedy_runs = [r for r in report.runs if r.policy == "greedy"]
    assert len(greedy_runs) == 2
    v0, v1 = greedy_runs[0].total_cost, greedy_runs[1].total_cost
    expected_mean = (v0 + v1) / 2.0
    expected_std = abs(v0 - v1) / 2.0

    greedy_agg = next(a for a in report.aggregated if a.policy == "greedy")
    assert greedy_agg.num_runs == 2
    assert math.isclose(greedy_agg.total_cost_mean, expected_mean, abs_tol=1e-9)
    assert math.isclose(greedy_agg.total_cost_std, expected_std, abs_tol=1e-9)


def test_export_benchmark_results_writes_valid_csv_and_json(tmp_path: Path) -> None:
    config = HospitalConfig(operating_rooms=1, boxes=2, doctors=3, shift_ticks=6)
    report = run_benchmark(
        profiles=("normal",),
        seeds=(0, 1),
        policies=("greedy", "astar", "minimax"),
        config=config,
        horizon=2,
        depth=1,
    )

    exported = export_benchmark_results(report, tmp_path / "results")

    assert set(exported.keys()) == {"runs_csv", "summary_csv", "json"}
    for path in exported.values():
        assert path.exists()
        assert path.stat().st_size > 0

    with exported["runs_csv"].open("r", encoding="utf-8", newline="") as fh:
        run_rows = list(csv.DictReader(fh))
    assert len(run_rows) == 6
    required_run_cols = {
        "scenario_name",
        "profile",
        "seed",
        "policy",
        "total_cost",
        "waiting_cost",
        "buffer_cost",
        "closing_cost",
        "mean_wait_severity_3",
        "max_wait_severity_3",
        "operating_room_occupancy",
        "box_occupancy",
        "doctor_occupancy",
        "buffer_operating_room_violations",
        "buffer_box_violations",
        "nodes_expanded",
        "alpha_beta_prunes",
        "compute_time_seconds",
    }
    assert required_run_cols.issubset(set(run_rows[0].keys()))

    with exported["summary_csv"].open("r", encoding="utf-8", newline="") as fh:
        summary_rows = list(csv.DictReader(fh))
    assert len(summary_rows) == 3
    assert {"profile", "policy", "num_runs", "total_cost_mean", "total_cost_std"}.issubset(
        set(summary_rows[0].keys())
    )

    payload = json.loads(exported["json"].read_text(encoding="utf-8"))
    assert payload["profiles"] == ["normal"]
    assert payload["policies"] == ["greedy", "astar", "minimax"]
    assert len(payload["runs"]) == 6
    assert len(payload["aggregated"]) == 3
    assert payload["config"]["operating_rooms"] == 1
    assert payload["config"]["shift_ticks"] == 6


def test_plot_gantt_generates_valid_png_with_and_without_assignments(
    tmp_path: Path,
) -> None:
    config = HospitalConfig(operating_rooms=1, boxes=2, doctors=3, shift_ticks=6)
    empty_result = run_simulation(config, [], GreedyPlanner())
    empty_png = plot_gantt(empty_result, tmp_path / "gantt_empty.png")
    assert empty_png.exists()
    assert empty_png.read_bytes().startswith(PNG_SIGNATURE)

    report = run_benchmark(
        profiles=("normal",),
        seeds=(0,),
        policies=("greedy",),
        config=config,
    )
    filled_png = plot_gantt(
        report.representative_results["greedy"],
        tmp_path / "gantt_filled.png",
    )
    assert filled_png.exists()
    assert filled_png.read_bytes().startswith(PNG_SIGNATURE)


def test_generate_benchmark_charts_creates_all_expected_pngs(tmp_path: Path) -> None:
    config = HospitalConfig(operating_rooms=1, boxes=2, doctors=3, shift_ticks=8)
    policies = ("greedy", "ucs", "astar", "expectimax", "minimax")
    report = run_benchmark(
        profiles=("normal",),
        seeds=(0, 1),
        policies=policies,
        config=config,
        horizon=2,
        depth=1,
    )

    charts = generate_benchmark_charts(report, tmp_path / "charts")

    expected_keys = {
        "cost_comparison",
        "wait_by_severity",
        "occupancy_comparison",
        "search_efficiency",
        *(f"gantt_{policy}" for policy in policies),
    }
    assert set(charts.keys()) == expected_keys
    for path in charts.values():
        assert path.exists()
        data = path.read_bytes()
        assert data.startswith(PNG_SIGNATURE)
        assert len(data) > 1000


def test_run_benchmark_preserves_custom_scenario_config_and_deduplicates_inputs(
    tmp_path: Path,
) -> None:
    custom_config = HospitalConfig(
        operating_rooms=1, boxes=1, doctors=2, shift_ticks=5
    )
    from hospital_planner.scenarios import generate_scenario

    custom_sc = generate_scenario(
        profile="oleada_urgencias", seed=3, config=custom_config
    )
    sc_report = run_benchmark(
        scenarios=(custom_sc,),
        policies=("greedy",),
    )
    assert sc_report.config == custom_config

    dedup_report = run_benchmark(
        profiles=("normal", "normal", "alta_saturacion"),
        seeds=(0, 0),
        policies=("greedy", "astar"),
        config=custom_config,
        horizon=2,
    )
    # 2 perfiles únicos x 1 semilla única x 2 políticas = 4 ejecuciones
    assert len(dedup_report.runs) == 4
    assert len(dedup_report.aggregated) == 4

    charts = generate_benchmark_charts(dedup_report, tmp_path / "multi_profile")
    assert "normal_cost_comparison" in charts
    assert "alta_saturacion_cost_comparison" in charts
    assert "gantt_normal_greedy" in charts
    assert "gantt_alta_saturacion_astar" in charts
    for path in charts.values():
        assert path.exists()
        assert path.read_bytes().startswith(PNG_SIGNATURE)


