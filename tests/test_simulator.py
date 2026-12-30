"""Tests de integración a través de la costura pública `run_simulation`."""

from __future__ import annotations

import pytest

from hospital_planner import (
    BufferTarget,
    CostWeights,
    GreedyPlanner,
    HospitalConfig,
    Patient,
    run_simulation,
)


def test_greedy_clinical_flow_and_exact_cost_single_critical_patient() -> None:
    """Un paciente de Gravedad 3 entra en Quirófano y acumula el coste exacto esperado."""
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=2,
        doctors_per_operating_room=1,
        shift_ticks=4,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=CostWeights(),
    )
    patients = [
        Patient(
            patient_id="P1",
            arrival_tick=0,
            severity=3,
            nominal_duration=2,
            actual_duration=2,
        )
    ]

    result = run_simulation(config, patients, GreedyPlanner())

    assert len(result.assignments) == 1
    assignment = result.assignments[0]
    assert assignment.patient_id == "P1"
    assert assignment.resource_kind == "operating_room"
    assert assignment.resource_index == 0
    assert assignment.start_tick == 0
    assert assignment.end_tick == 2
    assert assignment.wait_ticks == 0
    assert assignment.completed_within_shift is True

    assert result.unattended_patient_ids == ()
    assert result.overtime_patient_ids == ()
    assert result.buffer_operating_room_violations == 2
    assert result.buffer_box_violations == 0
    assert result.cost_breakdown.total_waiting_cost == pytest.approx(0.0)
    assert result.cost_breakdown.buffer_operating_room_cost == pytest.approx(16.0)
    assert result.cost_breakdown.buffer_box_cost == pytest.approx(0.0)
    assert result.cost_breakdown.total_closing_cost == pytest.approx(0.0)
    assert result.total_cost == pytest.approx(16.0)


def test_non_preemptive_flow_respects_actual_duration_and_severity_routing() -> None:
    """Una atención iniciada no se interrumpe ni siquiera ante Gravedad 3 y dura actual_duration."""
    # 1 Quirófano, 1 Box y solo 1 Doctor: un Paciente de Gravedad 1 que ocupa el Box
    # consume al único Doctor y no puede ser expulsado cuando llega Gravedad 3 en t=1.
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=1,
        doctors_per_operating_room=1,
        shift_ticks=8,
        buffer_target=BufferTarget(min_free_operating_rooms=0, min_free_boxes=0),
    )
    patients = [
        Patient("P_G1", arrival_tick=0, severity=1, nominal_duration=1, actual_duration=3),
        Patient("P_G3", arrival_tick=1, severity=3, nominal_duration=2, actual_duration=2),
        Patient("P_G2", arrival_tick=1, severity=2, nominal_duration=2, actual_duration=2),
    ]

    result = run_simulation(config, patients, GreedyPlanner())
    by_id = {rec.patient_id: rec for rec in result.assignments}

    # P_G1 entra en Box en t=0 y no se interrumpe hasta t=3 (su actual_duration=3)
    assert by_id["P_G1"].resource_kind == "box"
    assert by_id["P_G1"].start_tick == 0
    assert by_id["P_G1"].end_tick == 3

    # Al liberarse el único Doctor en t=3, Greedy prioriza Gravedad 3 sobre Gravedad 2
    assert by_id["P_G3"].resource_kind == "operating_room"
    assert by_id["P_G3"].start_tick == 3
    assert by_id["P_G3"].end_tick == 5
    assert by_id["P_G3"].wait_ticks == 2

    # Gravedad 2 entra en Box al liberarse el Doctor en t=5
    assert by_id["P_G2"].resource_kind == "box"
    assert by_id["P_G2"].start_tick == 5
    assert by_id["P_G2"].end_tick == 7
    assert by_id["P_G2"].wait_ticks == 4

    # Ningún tick excede las capacidades físicas
    for snap in result.snapshots:
        assert snap.busy_operating_rooms <= config.operating_rooms
        assert snap.busy_boxes <= config.boxes
        assert snap.used_doctors <= config.doctors


def test_capacity_invariants_under_saturation_and_dynamic_parametrization() -> None:
    """Modificar Quirófanos, Boxes, Doctores y Doctores/Quirófano altera la admisión y respeta límites."""
    patients = [
        Patient("P1", arrival_tick=0, severity=3, nominal_duration=3),
        Patient("P2", arrival_tick=0, severity=3, nominal_duration=3),
        Patient("P3", arrival_tick=0, severity=2, nominal_duration=2),
        Patient("P4", arrival_tick=0, severity=1, nominal_duration=2),
        Patient("P5", arrival_tick=1, severity=2, nominal_duration=2),
    ]

    tight_config = HospitalConfig(
        operating_rooms=2,
        boxes=2,
        doctors=3,
        doctors_per_operating_room=2,
        shift_ticks=6,
    )
    tight_result = run_simulation(tight_config, patients, GreedyPlanner())

    # Con 3 Doctores y 2 Doctores/Quirófano, en t=0 solo cabe 1 Quirófano (2 Doctores) + 1 Box (1 Doctor)
    assert tight_result.snapshots[0].busy_operating_rooms == 1
    assert tight_result.snapshots[0].busy_boxes == 1
    assert tight_result.snapshots[0].used_doctors == 3
    for snap in tight_result.snapshots:
        assert snap.busy_operating_rooms <= tight_config.operating_rooms
        assert snap.busy_boxes <= tight_config.boxes
        assert snap.used_doctors <= tight_config.doctors

    wide_config = HospitalConfig(
        operating_rooms=2,
        boxes=3,
        doctors=7,
        doctors_per_operating_room=2,
        shift_ticks=6,
    )
    wide_result = run_simulation(wide_config, patients, GreedyPlanner())

    # Con 7 Doctores caben los 2 Quirófanos (4 Doctores) y 2 Boxes (2 Doctores) en t=0
    assert wide_result.snapshots[0].busy_operating_rooms == 2
    assert wide_result.snapshots[0].busy_boxes == 2
    assert wide_result.snapshots[0].used_doctors == 6
    assert wide_result.total_cost < tight_result.total_cost


def test_exact_waiting_buffer_and_closing_overtime_costs() -> None:
    """Verifica el cálculo exacto de espera, Buffer, no atendidos y horas extra al cierre."""
    weights = CostWeights(
        wait_severity_3=50.0,
        wait_severity_2=10.0,
        wait_severity_1=1.0,
        buffer_operating_room_penalty=8.0,
        buffer_box_penalty=3.0,
        closing_severity_3=100.0,
        closing_severity_2=30.0,
        closing_severity_1=5.0,
    )
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=2,
        doctors_per_operating_room=1,
        shift_ticks=3,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=weights,
    )
    # t=0: llegan P1 (G3, dur=4) y P2 (G3, dur=2) y P3 (G1, dur=2)
    # - P1 entra en Quirófano en t=0 (end=4 -> en horas extra al cierre t=3)
    # - P3 entra en Box en t=0 (end=2 -> completa en t=2)
    # - P2 espera en t=0, t=1, t=2 (3 ticks de espera G3 -> 3*50 = 150) y queda no atendido al cierre (+100)
    # - Buffer Quirófano: violado en t=0, t=1, t=2 (3 * 8 = 24)
    # - Buffer Box: violado en t=0, t=1 (2 * 3 = 6); en t=2 el Box queda libre con 1 Doctor libre -> OK
    # - Cierre horas extra: P1 (G3) -> +100
    # Total esperado: 150 + 24 + 6 + 100 + 100 = 380.0
    patients = [
        Patient("P1", arrival_tick=0, severity=3, nominal_duration=4),
        Patient("P2", arrival_tick=0, severity=3, nominal_duration=2),
        Patient("P3", arrival_tick=0, severity=1, nominal_duration=2),
    ]

    result = run_simulation(config, patients, GreedyPlanner())

    assert result.unattended_patient_ids == ("P2",)
    assert result.overtime_patient_ids == ("P1",)
    assert result.wait_ticks_by_severity == {3: 3, 2: 0, 1: 0}
    assert result.max_wait_by_severity == {3: 3, 2: 0, 1: 0}
    assert result.buffer_operating_room_violations == 3
    assert result.buffer_box_violations == 2

    cb = result.cost_breakdown
    assert cb.total_waiting_cost == pytest.approx(150.0)
    assert cb.buffer_operating_room_cost == pytest.approx(24.0)
    assert cb.buffer_box_cost == pytest.approx(6.0)
    assert cb.unattended_closing_cost == pytest.approx(100.0)
    assert cb.overtime_closing_cost == pytest.approx(100.0)
    assert cb.total_cost == pytest.approx(380.0)


def test_simulator_rejects_invalid_planner_action() -> None:
    """Un planificador que excede la capacidad disponible provoca ValueError."""
    from hospital_planner import Action, HospitalState

    class _OverbookingPlanner:
        name = "overbooking"

        def choose_action(
            self, state: HospitalState, config: HospitalConfig
        ) -> Action:
            return Action(admit_severity_3=2)

    config = HospitalConfig(operating_rooms=1, boxes=1, doctors=2, shift_ticks=2)
    patients = [
        Patient("P1", arrival_tick=0, severity=3, nominal_duration=1),
        Patient("P2", arrival_tick=0, severity=3, nominal_duration=1),
    ]

    with pytest.raises(ValueError, match="Quirófanos"):
        run_simulation(config, patients, _OverbookingPlanner())

