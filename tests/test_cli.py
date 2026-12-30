"""Tests de integración a través de la costura pública de la CLI (`simulate`)."""

from __future__ import annotations

import subprocess
import sys

from hospital_planner.cli import main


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
