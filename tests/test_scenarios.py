"""Tests de generación sintética de escenarios y serialización JSON/CSV."""

from __future__ import annotations

from pathlib import Path

import pytest

from hospital_planner.models import (
    BufferTarget,
    CostWeights,
    HospitalConfig,
    Patient,
    Scenario,
)
from hospital_planner.planner import GreedyPlanner
from hospital_planner.scenarios import (
    SCENARIO_PROFILES,
    generate_scenario,
    load_scenario,
    save_scenario,
)
from hospital_planner.simulator import run_simulation


def test_generate_scenario_is_reproducible_by_seed() -> None:
    """Invocar el generador dos veces con misma semilla y parámetros devuelve el mismo escenario."""
    config = HospitalConfig(operating_rooms=2, boxes=4, doctors=5, shift_ticks=32)

    scenario_a = generate_scenario(profile="normal", seed=42, config=config)
    scenario_b = generate_scenario(profile="normal", seed=42, config=config)
    scenario_other = generate_scenario(profile="normal", seed=99, config=config)

    assert scenario_a == scenario_b
    assert scenario_a.seed == 42
    assert scenario_a.profile == "normal"
    assert scenario_a.config == config
    assert len(scenario_a.patients) > 0
    assert scenario_a.patients != scenario_other.patients


@pytest.mark.parametrize("profile", SCENARIO_PROFILES)
def test_generate_scenario_profiles_produce_valid_patients_and_simulate(
    profile: str,
) -> None:
    """Los tres perfiles generan Pacientes válidos y se ejecutan con éxito en run_simulation."""
    config = HospitalConfig(operating_rooms=2, boxes=4, doctors=5, shift_ticks=32)
    scenario = generate_scenario(profile=profile, seed=7, config=config)  # type: ignore[arg-type]

    assert scenario.profile == profile
    assert scenario.config == config
    assert len(scenario.patients) > 0

    seen_ids: set[str] = set()
    for patient in scenario.patients:
        assert patient.patient_id not in seen_ids
        seen_ids.add(patient.patient_id)
        assert 0 <= patient.arrival_tick < config.shift_ticks
        assert patient.severity in (1, 2, 3)
        assert patient.nominal_duration >= 1
        assert patient.actual_duration is not None
        assert patient.actual_duration >= 1

    # Debe poder simularse de principio a fin sin violar invariantes
    result = run_simulation(scenario.config, scenario.patients, GreedyPlanner())
    assert result.total_cost >= 0.0
    assert len(result.snapshots) == config.shift_ticks


def test_generate_scenario_profiles_have_distinct_load_and_duration_variation() -> None:
    """Los perfiles modelan cargas diferenciadas y duraciones reales corta/nominal/prolongada."""
    config = HospitalConfig(shift_ticks=32)
    normal_counts: list[int] = []
    saturated_counts: list[int] = []
    surge_mid_urgent = 0
    surge_edge_urgent = 0

    saw_shorter = False
    saw_nominal = False
    saw_longer = False

    for seed in range(10):
        normal = generate_scenario(profile="normal", seed=seed, config=config)
        saturated = generate_scenario(profile="alta_saturacion", seed=seed, config=config)
        surge = generate_scenario(profile="oleada_urgencias", seed=seed, config=config)

        normal_counts.append(len(normal.patients))
        saturated_counts.append(len(saturated.patients))

        for p in surge.patients:
            if p.severity in (2, 3):
                if 10 <= p.arrival_tick < 22:
                    surge_mid_urgent += 1
                else:
                    surge_edge_urgent += 1

        for p in (*normal.patients, *saturated.patients, *surge.patients):
            assert p.actual_duration is not None
            if p.actual_duration < p.nominal_duration:
                saw_shorter = True
            elif p.actual_duration == p.nominal_duration:
                saw_nominal = True
            else:
                saw_longer = True

    assert sum(saturated_counts) > sum(normal_counts)
    assert surge_mid_urgent > surge_edge_urgent
    assert saw_shorter and saw_nominal and saw_longer


def test_generate_scenario_rejects_unknown_profile() -> None:
    """Un perfil desconocido debe lanzar ValueError."""
    with pytest.raises(ValueError):
        generate_scenario(profile="perfil_invalido", seed=1)  # type: ignore[arg-type]


def _build_custom_scenario() -> Scenario:
    """Construye un escenario con configuración no estándar y Pacientes variados."""
    config = HospitalConfig(
        operating_rooms=3,
        boxes=5,
        doctors=7,
        doctors_per_operating_room=2,
        doctors_per_box=1,
        shift_ticks=20,
        tick_minutes=10,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=2),
        cost_weights=CostWeights(
            wait_severity_3=60.0,
            wait_severity_2=12.0,
            wait_severity_1=1.5,
            buffer_operating_room_penalty=9.5,
            buffer_box_penalty=4.0,
            closing_severity_3=120.0,
            closing_severity_2=35.0,
            closing_severity_1=6.0,
        ),
    )
    patients = (
        Patient("P001", arrival_tick=0, severity=3, nominal_duration=4, actual_duration=5),
        Patient("P002", arrival_tick=1, severity=2, nominal_duration=3, actual_duration=None),
        Patient("P003", arrival_tick=2, severity=1, nominal_duration=2, actual_duration=1),
    )
    return Scenario(
        name="custom_test_case",
        config=config,
        patients=patients,
        profile="alta_saturacion",
        seed=123,
    )


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_save_and_load_scenario_round_trip_lossless(
    tmp_path: Path,
    suffix: str,
) -> None:
    """Guardar y cargar en JSON o CSV conserva íntegramente Pacientes y configuración."""
    original = _build_custom_scenario()
    target = tmp_path / f"scenario{suffix}"

    saved_path = save_scenario(original, target)
    assert saved_path == target
    assert target.exists()

    loaded = load_scenario(target)
    assert loaded == original

    # La simulación sobre el escenario cargado debe coincidir exactamente con la original
    orig_result = run_simulation(original.config, original.patients, GreedyPlanner())
    loaded_result = run_simulation(loaded.config, loaded.patients, GreedyPlanner())
    assert loaded_result == orig_result


def test_load_plain_manual_csv_without_metadata_header(tmp_path: Path) -> None:
    """Un CSV manual sin cabecera de metadatos se carga con configuración por defecto."""
    csv_path = tmp_path / "manual_case.csv"
    csv_path.write_text(
        "patient_id,arrival_tick,severity,nominal_duration,actual_duration\n"
        "M1,0,3,4,4\n"
        "M2,2,2,3,\n"
        "M3,3,1,2,3\n",
        encoding="utf-8",
    )

    loaded = load_scenario(csv_path)
    assert loaded.name == "manual_case"
    assert loaded.profile is None
    assert loaded.seed is None
    assert loaded.config == HospitalConfig()
    assert loaded.patients == (
        Patient("M1", arrival_tick=0, severity=3, nominal_duration=4, actual_duration=4),
        Patient("M2", arrival_tick=2, severity=2, nominal_duration=3, actual_duration=None),
        Patient("M3", arrival_tick=3, severity=1, nominal_duration=2, actual_duration=3),
    )


def test_scenario_io_rejects_unsupported_extension(tmp_path: Path) -> None:
    """Las extensiones distintas de .json y .csv deben lanzar ValueError."""
    scenario = generate_scenario(profile="normal", seed=1)
    bad_path = tmp_path / "scenario.txt"

    with pytest.raises(ValueError):
        save_scenario(scenario, bad_path)

    bad_path.write_text("contenido", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenario(bad_path)


def test_csv_round_trip_preserves_patient_id_starting_with_hash(tmp_path: Path) -> None:
    """Un Paciente cuyo identificador empieza por '#' no se pierde al recargar el CSV."""
    scenario = Scenario(
        name="hash_id_case",
        config=HospitalConfig(),
        patients=(
            Patient("#001", arrival_tick=0, severity=3, nominal_duration=3, actual_duration=3),
            Patient("P002", arrival_tick=1, severity=1, nominal_duration=2, actual_duration=2),
        ),
    )
    csv_path = tmp_path / "hash_ids.csv"
    save_scenario(scenario, csv_path)
    assert load_scenario(csv_path) == scenario


def test_load_partial_json_config_uses_defaults_and_rejects_invalid_inputs(
    tmp_path: Path,
) -> None:
    """JSON parcial usa defaults de HospitalConfig; duplicados y CSV malformado lanzan ValueError."""
    partial_json = tmp_path / "partial.json"
    partial_json.write_text(
        '{"name": "parcial", "config": {"operating_rooms": 3}, '
        '"patients": [{"patient_id": "P1", "arrival_tick": 0, "severity": 2, "nominal_duration": 2}]}\n',
        encoding="utf-8",
    )
    loaded = load_scenario(partial_json)
    assert loaded.config.operating_rooms == 3
    assert loaded.config.boxes == HospitalConfig().boxes
    assert loaded.config.cost_weights == HospitalConfig().cost_weights

    # Identificadores duplicados fallan inmediatamente al construir Scenario
    with pytest.raises(ValueError):
        Scenario(
            name="dup",
            config=HospitalConfig(),
            patients=(
                Patient("P1", arrival_tick=0, severity=1, nominal_duration=2),
                Patient("P1", arrival_tick=1, severity=2, nominal_duration=2),
            ),
        )

    # CSV sin columnas obligatorias o con patient_id ausente falla con ValueError
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("patient_id,arrival_tick\n,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenario(bad_csv)
