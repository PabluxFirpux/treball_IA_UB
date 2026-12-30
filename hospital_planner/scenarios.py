"""Generador sintético reproducible de escenarios hospitalarios e I/O JSON/CSV."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from hospital_planner.models import (
    BufferTarget,
    CostWeights,
    HospitalConfig,
    Patient,
    Scenario,
    ScenarioProfile,
    Severity,
)

SCENARIO_PROFILES: tuple[ScenarioProfile, ...] = (
    "normal",
    "alta_saturacion",
    "oleada_urgencias",
)

# Distribución discretizada de variación de duración real: corta 20%, nominal 60%, prolongada 20%.
_DURATION_VARIATION_PROBS: tuple[float, float, float] = (0.20, 0.60, 0.20)


@dataclass(frozen=True)
class _SurgeWindow:
    """Ventana temporal con tasas elevadas de llegada durante la Jornada."""

    rates: dict[Severity, float]
    start_ratio: float
    end_ratio: float


@dataclass(frozen=True)
class _ProfileSpec:
    """Parámetros de tasa de llegada por tick para un perfil sintético."""

    base_rates: dict[Severity, float]
    surge: _SurgeWindow | None = None


_PROFILE_SPECS: dict[ScenarioProfile, _ProfileSpec] = {
    "normal": _ProfileSpec(
        base_rates={1: 0.35, 2: 0.25, 3: 0.12},
    ),
    "alta_saturacion": _ProfileSpec(
        base_rates={1: 0.65, 2: 0.50, 3: 0.25},
    ),
    "oleada_urgencias": _ProfileSpec(
        base_rates={1: 0.25, 2: 0.12, 3: 0.05},
        surge=_SurgeWindow(
            rates={1: 0.25, 2: 0.70, 3: 0.45},
            start_ratio=1.0 / 3.0,
            end_ratio=2.0 / 3.0,
        ),
    ),
}

_NOMINAL_DURATION_OPTIONS: dict[Severity, tuple[tuple[int, ...], tuple[float, ...]]] = {
    1: ((2, 3), (0.60, 0.40)),
    2: ((2, 3, 4), (0.30, 0.50, 0.20)),
    3: ((3, 4, 5), (0.30, 0.45, 0.25)),
}

_VARIATION_DELTAS: dict[Severity, tuple[int, int, int]] = {
    1: (-1, 0, 1),
    2: (-1, 0, 1),
    3: (-1, 0, 2),
}


def _sample_durations(
    rng: np.random.Generator,
    severity: Severity,
) -> tuple[int, int]:
    """Muestrea duración nominal y duración real discretizada (corta/nominal/prolongada)."""
    options, probs = _NOMINAL_DURATION_OPTIONS[severity]
    nominal = int(rng.choice(options, p=probs))
    delta = int(rng.choice(_VARIATION_DELTAS[severity], p=_DURATION_VARIATION_PROBS))
    actual = max(1, nominal + delta)
    return nominal, actual


def generate_scenario(
    profile: ScenarioProfile = "normal",
    seed: int = 0,
    config: HospitalConfig | None = None,
    name: str | None = None,
) -> Scenario:
    """Genera un escenario sintético reproducible para la Jornada y perfil dados."""
    if profile not in _PROFILE_SPECS:
        valid = ", ".join(SCENARIO_PROFILES)
        raise ValueError(f"Perfil de escenario desconocido '{profile}'. Válidos: {valid}")

    hospital_config = config if config is not None else HospitalConfig()
    spec = _PROFILE_SPECS[profile]
    rng = np.random.default_rng(seed)

    surge_start = (
        int(hospital_config.shift_ticks * spec.surge.start_ratio)
        if spec.surge is not None
        else 0
    )
    surge_end = (
        int(hospital_config.shift_ticks * spec.surge.end_ratio)
        if spec.surge is not None
        else 0
    )

    patients: list[Patient] = []
    counter = 1
    for tick in range(hospital_config.shift_ticks):
        rates = (
            spec.surge.rates
            if spec.surge is not None and surge_start <= tick < surge_end
            else spec.base_rates
        )

        for severity in (3, 2, 1):
            arrivals = int(rng.poisson(rates[severity]))
            for _ in range(arrivals):
                nominal, actual = _sample_durations(rng, severity)
                patients.append(
                    Patient(
                        patient_id=f"P{counter:03d}",
                        arrival_tick=tick,
                        severity=severity,
                        nominal_duration=nominal,
                        actual_duration=actual,
                    )
                )
                counter += 1

    scenario_name = name if name is not None else f"{profile}_seed{seed}"
    return Scenario(
        name=scenario_name,
        config=hospital_config,
        patients=tuple(patients),
        profile=profile,
        seed=seed,
    )


_CSV_METADATA_PREFIX = "# hospital_planner_metadata: "
_CSV_REQUIRED_FIELDS = (
    "patient_id",
    "arrival_tick",
    "severity",
    "nominal_duration",
)
_CSV_FIELDNAMES = (*_CSV_REQUIRED_FIELDS, "actual_duration")


def _validate_scenario_path(path: str | Path) -> tuple[Path, str]:
    """Valida que la ruta tenga extensión .json o .csv y devuelve (Path, suffix)."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in (".json", ".csv"):
        raise ValueError(
            f"Formato de escenario no soportado '{suffix}'. Usa .json o .csv."
        )
    return target, suffix


def _config_from_dict(raw: dict[str, Any]) -> HospitalConfig:
    """Reconstruye HospitalConfig aplicando valores por defecto si falta algún campo."""
    defaults = HospitalConfig()
    default_buf = defaults.buffer_target
    default_w = defaults.cost_weights
    buffer_raw = raw.get("buffer_target") or {}
    weights_raw = raw.get("cost_weights") or {}

    return HospitalConfig(
        operating_rooms=int(raw.get("operating_rooms", defaults.operating_rooms)),
        boxes=int(raw.get("boxes", defaults.boxes)),
        doctors=int(raw.get("doctors", defaults.doctors)),
        doctors_per_operating_room=int(
            raw.get("doctors_per_operating_room", defaults.doctors_per_operating_room)
        ),
        doctors_per_box=int(raw.get("doctors_per_box", defaults.doctors_per_box)),
        shift_ticks=int(raw.get("shift_ticks", defaults.shift_ticks)),
        tick_minutes=int(raw.get("tick_minutes", defaults.tick_minutes)),
        buffer_target=BufferTarget(
            min_free_operating_rooms=int(
                buffer_raw.get(
                    "min_free_operating_rooms", default_buf.min_free_operating_rooms
                )
            ),
            min_free_boxes=int(
                buffer_raw.get("min_free_boxes", default_buf.min_free_boxes)
            ),
        ),
        cost_weights=CostWeights(
            wait_severity_3=float(
                weights_raw.get("wait_severity_3", default_w.wait_severity_3)
            ),
            wait_severity_2=float(
                weights_raw.get("wait_severity_2", default_w.wait_severity_2)
            ),
            wait_severity_1=float(
                weights_raw.get("wait_severity_1", default_w.wait_severity_1)
            ),
            buffer_operating_room_penalty=float(
                weights_raw.get(
                    "buffer_operating_room_penalty",
                    default_w.buffer_operating_room_penalty,
                )
            ),
            buffer_box_penalty=float(
                weights_raw.get("buffer_box_penalty", default_w.buffer_box_penalty)
            ),
            closing_severity_3=float(
                weights_raw.get("closing_severity_3", default_w.closing_severity_3)
            ),
            closing_severity_2=float(
                weights_raw.get("closing_severity_2", default_w.closing_severity_2)
            ),
            closing_severity_1=float(
                weights_raw.get("closing_severity_1", default_w.closing_severity_1)
            ),
        ),
    )


def _parse_profile(raw: Any) -> ScenarioProfile | None:
    """Valida el perfil opcional leído desde disco."""
    if raw is None:
        return None
    if raw not in _PROFILE_SPECS:
        raise ValueError(f"Perfil de escenario inválido en archivo: {raw!r}")
    return cast(ScenarioProfile, raw)


def _parse_severity(raw: Any) -> Severity:
    """Convierte y valida la Gravedad (1–3) de un Paciente."""
    value = int(raw)
    if value not in (1, 2, 3):
        raise ValueError(f"Gravedad inválida: {raw!r}")
    return cast(Severity, value)


def _patient_to_dict(patient: Patient) -> dict[str, Any]:
    """Serializa un Paciente a diccionario."""
    return {
        "patient_id": patient.patient_id,
        "arrival_tick": patient.arrival_tick,
        "severity": patient.severity,
        "nominal_duration": patient.nominal_duration,
        "actual_duration": patient.actual_duration,
    }


def _patient_from_dict(raw: dict[str, Any]) -> Patient:
    """Reconstruye un Paciente desde un diccionario JSON o fila CSV validando campos."""
    for field_name in _CSV_REQUIRED_FIELDS:
        if field_name not in raw or raw[field_name] is None or raw[field_name] == "":
            raise ValueError(
                f"Falta el campo obligatorio '{field_name}' al cargar un Paciente."
            )

    raw_actual = raw.get("actual_duration")
    actual_duration: int | None
    if raw_actual is None or raw_actual == "":
        actual_duration = None
    else:
        actual_duration = int(raw_actual)

    return Patient(
        patient_id=str(raw["patient_id"]),
        arrival_tick=int(raw["arrival_tick"]),
        severity=_parse_severity(raw["severity"]),
        nominal_duration=int(raw["nominal_duration"]),
        actual_duration=actual_duration,
    )


def _metadata_dict(scenario: Scenario) -> dict[str, Any]:
    """Construye el bloque de metadatos y configuración del escenario."""
    return {
        "name": scenario.name,
        "profile": scenario.profile,
        "seed": scenario.seed,
        "config": asdict(scenario.config),
    }


def _scenario_from_metadata(
    metadata: dict[str, Any] | None,
    patients: tuple[Patient, ...],
    default_name: str,
) -> Scenario:
    """Reconstruye un Scenario a partir de metadatos opcionales y la lista de Pacientes."""
    if metadata is None:
        return Scenario(
            name=default_name,
            config=HospitalConfig(),
            patients=patients,
            profile=None,
            seed=None,
        )

    return Scenario(
        name=str(metadata.get("name", default_name)),
        config=(
            _config_from_dict(metadata["config"])
            if "config" in metadata and metadata["config"] is not None
            else HospitalConfig()
        ),
        patients=patients,
        profile=_parse_profile(metadata.get("profile")),
        seed=None if metadata.get("seed") is None else int(metadata["seed"]),
    )


def save_scenario(scenario: Scenario, path: str | Path) -> Path:
    """Guarda un escenario en formato JSON (.json) o CSV (.csv) sin pérdida."""
    target, suffix = _validate_scenario_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".json":
        payload = {
            **_metadata_dict(scenario),
            "patients": [_patient_to_dict(p) for p in scenario.patients],
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    # Formato CSV con línea de metadatos comentada para round-trip sin pérdida
    buffer = io.StringIO()
    metadata_json = json.dumps(_metadata_dict(scenario), ensure_ascii=False)
    buffer.write(f"{_CSV_METADATA_PREFIX}{metadata_json}\n")
    writer = csv.DictWriter(
        buffer,
        fieldnames=_CSV_FIELDNAMES,
        lineterminator="\n",
    )
    writer.writeheader()
    for patient in scenario.patients:
        writer.writerow(_patient_to_dict(patient))
    target.write_text(buffer.getvalue(), encoding="utf-8")
    return target


def load_scenario(path: str | Path) -> Scenario:
    """Carga un escenario desde formato JSON (.json) o CSV (.csv)."""
    source, suffix = _validate_scenario_path(path)

    if suffix == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
        patients = tuple(_patient_from_dict(item) for item in raw["patients"])
        return _scenario_from_metadata(raw, patients, default_name=source.stem)

    # Formato CSV: solo se interpretan líneas '#' antes de la cabecera de columnas
    lines = source.read_text(encoding="utf-8").splitlines()
    metadata: dict[str, Any] | None = None
    data_lines: list[str] = []
    header_seen = False
    for line in lines:
        if not header_seen:
            if line.startswith(_CSV_METADATA_PREFIX):
                metadata = json.loads(line[len(_CSV_METADATA_PREFIX) :])
                continue
            if line.lstrip().startswith("#") or not line.strip():
                continue
            header_seen = True
            data_lines.append(line)
        elif line.strip():
            data_lines.append(line)

    reader = csv.DictReader(data_lines)
    if reader.fieldnames is None or not set(_CSV_REQUIRED_FIELDS).issubset(
        set(reader.fieldnames)
    ):
        raise ValueError(
            "El archivo CSV debe incluir las columnas obligatorias: "
            + ", ".join(_CSV_REQUIRED_FIELDS)
        )

    patients = tuple(_patient_from_dict(row) for row in reader)
    return _scenario_from_metadata(metadata, patients, default_name=source.stem)
