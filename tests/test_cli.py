"""Tests de integración a través de la costura pública de la CLI (`simulate`)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from hospital_planner.cli import main
from hospital_planner.scenarios import load_scenario


def test_cli_simulate_prints_spanish_summary_and_respects_resource_flags(
    capsys,
) -> None:
    """El subcomando `simulate` acepta flags de recursos y muestra el resumen en español."""
    exit_code = main(
        [
            "simulate",
            "--operating-rooms",
            "2",
            "--boxes",
            "3",
            "--doctors",
            "4",
            "--doctors-per-or",
            "1",
            "--ticks",
            "16",
            "--buffer-or",
            "1",
            "--buffer-boxes",
            "1",
            "--wait-weights",
            "50",
            "10",
            "1",
            "--buffer-penalties",
            "8",
            "3",
            "--closing-weights",
            "100",
            "30",
            "5",
            "--policy",
            "greedy",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de simulación" in out
    assert "Política: greedy" in out
    assert "Quirófanos: 2" in out
    assert "Boxes: 3" in out
    assert "Doctores: 4" in out
    assert "Jornada: 16 ticks" in out
    assert "Coste total:" in out
    assert "Buffer" in out


def test_cli_simulate_cost_changes_with_custom_weights_and_resources(
    capsys,
) -> None:
    """Cambiar recursos y pesos por flags de CLI cambia el coste total reportado."""
    main(
        [
            "simulate",
            "--operating-rooms",
            "1",
            "--boxes",
            "1",
            "--doctors",
            "1",
            "--ticks",
            "12",
        ]
    )
    tight_out = capsys.readouterr().out

    main(
        [
            "simulate",
            "--operating-rooms",
            "3",
            "--boxes",
            "5",
            "--doctors",
            "10",
            "--ticks",
            "12",
        ]
    )
    wide_out = capsys.readouterr().out

    tight_cost = float(
        [line for line in tight_out.splitlines() if "Coste total:" in line][0]
        .split("Coste total:")[1]
        .strip()
    )
    wide_cost = float(
        [line for line in wide_out.splitlines() if "Coste total:" in line][0]
        .split("Coste total:")[1]
        .strip()
    )
    assert wide_cost < tight_cost

    # Duplicar todos los pesos de coste por flags de CLI debe duplicar exactamente el coste total
    main(
        [
            "simulate",
            "--operating-rooms",
            "1",
            "--boxes",
            "1",
            "--doctors",
            "1",
            "--ticks",
            "12",
            "--wait-weights",
            "100",
            "20",
            "2",
            "--buffer-penalties",
            "16",
            "6",
            "--closing-weights",
            "200",
            "60",
            "10",
        ]
    )
    doubled_out = capsys.readouterr().out
    doubled_cost = float(
        [line for line in doubled_out.splitlines() if "Coste total:" in line][0]
        .split("Coste total:")[1]
        .strip()
    )
    assert doubled_cost == tight_cost * 2.0


def test_cli_module_invocation_via_subprocess() -> None:
    """Verifica la ejecución real de `python -m hospital_planner simulate`."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hospital_planner",
            "simulate",
            "--operating-rooms",
            "2",
            "--boxes",
            "4",
            "--doctors",
            "5",
            "--ticks",
            "16",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Resumen de simulación" in proc.stdout
    assert "Coste total:" in proc.stdout


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli_generate_creates_scenario_and_simulate_loads_and_overrides(
    tmp_path: Path,
    capsys,
    suffix: str,
) -> None:
    """`generate` crea JSON/CSV y `simulate --scenario` lo carga permitiendo sobrescribir recursos."""
    scenario_path = tmp_path / f"oleada{suffix}"

    gen_code = main(
        [
            "generate",
            "--profile",
            "oleada_urgencias",
            "--seed",
            "11",
            "--output",
            str(scenario_path),
            "--operating-rooms",
            "3",
            "--boxes",
            "5",
            "--doctors",
            "7",
            "--ticks",
            "24",
        ]
    )
    assert gen_code == 0
    assert scenario_path.exists()
    gen_out = capsys.readouterr().out
    assert "Escenario generado" in gen_out

    loaded = load_scenario(scenario_path)
    assert loaded.profile == "oleada_urgencias"
    assert loaded.seed == 11
    assert loaded.config.operating_rooms == 3
    assert loaded.config.boxes == 5
    assert loaded.config.doctors == 7
    assert loaded.config.shift_ticks == 24

    # `simulate --scenario` sin flags de recursos usa la configuración embebida
    sim_code = main(["simulate", "--scenario", str(scenario_path)])
    assert sim_code == 0
    sim_out = capsys.readouterr().out
    assert "Quirófanos: 3" in sim_out
    assert "Boxes: 5" in sim_out
    assert "Doctores: 7" in sim_out
    assert "Jornada: 24 ticks" in sim_out

    # Sobrescribir Quirófanos, Boxes y Doctores por flags mantiene el resto del escenario
    override_code = main(
        [
            "simulate",
            "--scenario",
            str(scenario_path),
            "--operating-rooms",
            "1",
            "--boxes",
            "2",
            "--doctors",
            "2",
        ]
    )
    assert override_code == 0
    override_out = capsys.readouterr().out
    assert "Quirófanos: 1" in override_out
    assert "Boxes: 2" in override_out
    assert "Doctores: 2" in override_out
    assert "Jornada: 24 ticks" in override_out


@pytest.mark.parametrize("policy", ["ucs", "astar"])
def test_cli_simulate_supports_ucs_and_astar_with_horizon(
    capsys,
    policy: str,
) -> None:
    """`simulate` admite las políticas `ucs` y `astar` con `--horizon` configurable."""
    exit_code = main(
        [
            "simulate",
            "--policy",
            policy,
            "--horizon",
            "3",
            "--operating-rooms",
            "2",
            "--boxes",
            "3",
            "--doctors",
            "4",
            "--ticks",
            "12",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de simulación" in out
    assert f"Política: {policy}" in out
    assert "Coste total:" in out



def test_cli_simulate_supports_expectimax_with_depth_and_probabilities(
    capsys,
) -> None:
    """`simulate` admite la política `expectimax` con parámetros de profundidad y probabilidades."""
    exit_code = main(
        [
            "simulate",
            "--policy",
            "expectimax",
            "--depth",
            "2",
            "--duration-probs",
            "0.25",
            "0.50",
            "0.25",
            "--arrival-prob-g3",
            "0.20",
            "--arrival-prob-g2",
            "0.30",
            "--operating-rooms",
            "2",
            "--boxes",
            "3",
            "--doctors",
            "4",
            "--ticks",
            "12",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de simulación" in out
    assert "Política: expectimax" in out
    assert "Coste total:" in out



@pytest.mark.parametrize("extra_flags", [[], ["--no-alpha-beta"]])
def test_cli_simulate_supports_minimax_with_depth_and_adversary_budget(
    capsys,
    extra_flags: list[str],
) -> None:
    """`simulate` admite la política `minimax` con profundidad, presupuesto adversarial y poda Alfa-Beta."""
    exit_code = main(
        [
            "simulate",
            "--policy",
            "minimax",
            "--depth",
            "2",
            "--adversary-budget",
            "1",
            *extra_flags,
            "--operating-rooms",
            "2",
            "--boxes",
            "3",
            "--doctors",
            "4",
            "--ticks",
            "12",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de simulación" in out
    assert "Política: minimax" in out
    assert "Coste total:" in out


def test_cli_benchmark_e2e_generates_csv_json_and_png_charts(
    tmp_path: Path,
    capsys,
) -> None:
    """`benchmark` ejecuta todas las políticas y genera CSV, JSON y todas las gráficas PNG."""
    out_dir = tmp_path / "bench_out"
    policies = ["greedy", "ucs", "astar", "expectimax", "minimax"]

    exit_code = main(
        [
            "benchmark",
            "--profiles",
            "normal",
            "--seeds",
            "2",
            "--policies",
            *policies,
            "--horizon",
            "2",
            "--depth",
            "1",
            "--operating-rooms",
            "1",
            "--boxes",
            "2",
            "--doctors",
            "3",
            "--ticks",
            "6",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de benchmark" in out
    assert "normal" in out

    assert (out_dir / "runs.csv").exists()
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "benchmark_results.json").exists()

    png_sig = b"\x89PNG\r\n\x1a\n"
    expected_pngs = [
        "cost_comparison.png",
        "wait_by_severity.png",
        "occupancy_comparison.png",
        "search_efficiency.png",
        *(f"gantt_{p}.png" for p in policies),
    ]
    for filename in expected_pngs:
        path = out_dir / filename
        assert path.exists(), f"Falta imagen esperada: {filename}"
        assert path.read_bytes().startswith(png_sig)


def test_cli_benchmark_supports_custom_scenario_file(
    tmp_path: Path,
    capsys,
) -> None:
    """`benchmark` acepta un archivo de escenario JSON/CSV mediante `--scenario`."""
    scenario_path = tmp_path / "custom.json"
    out_dir = tmp_path / "bench_custom"

    gen_code = main(
        [
            "generate",
            "--profile",
            "oleada_urgencias",
            "--seed",
            "7",
            "--operating-rooms",
            "1",
            "--boxes",
            "2",
            "--doctors",
            "3",
            "--ticks",
            "6",
            "--output",
            str(scenario_path),
        ]
    )
    assert gen_code == 0
    capsys.readouterr()

    exit_code = main(
        [
            "benchmark",
            "--scenario",
            str(scenario_path),
            "--policies",
            "greedy",
            "astar",
            "--horizon",
            "2",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Resumen de benchmark" in out
    assert (out_dir / "runs.csv").exists()
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "benchmark_results.json").exists()
    assert (out_dir / "cost_comparison.png").exists()
    assert (out_dir / "gantt_greedy.png").exists()
    assert (out_dir / "gantt_astar.png").exists()
