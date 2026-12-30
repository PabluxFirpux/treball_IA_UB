"""Tests del planificador Expectimax en las costuras `run_simulation` y `choose_action`."""

from __future__ import annotations

import pytest

from hospital_planner import (
    BufferTarget,
    CostWeights,
    DurationVariationProbs,
    ExpectimaxPlanner,
    GreedyPlanner,
    HospitalConfig,
    HospitalState,
    Patient,
    generate_scenario,
    run_simulation,
)


def test_expectimax_respects_all_resource_invariants_and_records_metrics() -> None:
    """Expectimax respeta Quirófanos, Boxes, Doctores, no-expulsión y registra métricas."""
    config = HospitalConfig(
        operating_rooms=2,
        boxes=3,
        doctors=4,
        doctors_per_operating_room=2,
        shift_ticks=14,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
    )
    scenario = generate_scenario(
        profile="oleada_urgencias",
        seed=7,
        config=config,
    )

    planner = ExpectimaxPlanner(
        depth=2,
        duration_probs=DurationVariationProbs(short=0.20, nominal=0.60, prolonged=0.20),
        arrival_prob_severity_3=0.15,
        arrival_prob_severity_2=0.25,
    )
    result = run_simulation(config, scenario.patients, planner)

    assert result.policy_name == "expectimax"
    assert planner.decisions_made == config.shift_ticks
    assert planner.total_nodes_evaluated > 0
    assert planner.total_planning_time_seconds >= 0.0

    patients_by_id = {p.patient_id: p for p in scenario.patients}
    for snap in result.snapshots:
        assert snap.busy_operating_rooms <= config.operating_rooms
        assert snap.busy_boxes <= config.boxes
        assert snap.used_doctors <= config.doctors
        expected_doctors = (
            snap.busy_operating_rooms * config.doctors_per_operating_room
            + snap.busy_boxes * config.doctors_per_box
        )
        assert snap.used_doctors == expected_doctors

    for rec in result.assignments:
        patient = patients_by_id[rec.patient_id]
        if rec.severity == 3:
            assert rec.resource_kind == "operating_room"
        else:
            assert rec.resource_kind == "box"
        assert rec.start_tick >= patient.arrival_tick
        assert rec.end_tick - rec.start_tick == patient.effective_actual_duration


def test_expectimax_validates_depth_and_probabilities() -> None:
    """Expectimax rechaza profundidad < 1 o probabilidades fuera de rango o sin suma 1."""
    with pytest.raises(ValueError, match="depth"):
        ExpectimaxPlanner(depth=0)

    with pytest.raises(ValueError, match="prob"):
        DurationVariationProbs(short=0.5, nominal=0.5, prolonged=0.5)

    with pytest.raises(ValueError, match="prob"):
        DurationVariationProbs(short=-0.1, nominal=0.6, prolonged=0.5)

    with pytest.raises(ValueError, match="arrival_prob_severity_3"):
        ExpectimaxPlanner(arrival_prob_severity_3=1.2)

    with pytest.raises(ValueError, match="arrival_prob_severity_2"):
        ExpectimaxPlanner(arrival_prob_severity_2=-0.05)


def test_expectimax_reserves_buffer_for_unforeseen_severity_3_and_beats_greedy() -> None:
    """Ante llegadas imprevistas de Gravedad 3 tras Gravedad 1, Expectimax reserva Buffer y reduce el coste."""
    # 1 Quirófano, 1 Box y 1 Doctor compartido: si el Doctor atiende Gravedad 1 en t=0,
    # no queda Doctor libre para el Paciente de Gravedad 3 que llega en t=1.
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=1,
        doctors_per_operating_room=1,
        shift_ticks=8,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=CostWeights(),
    )
    patients = (
        Patient("P1", arrival_tick=0, severity=1, nominal_duration=3, actual_duration=3),
        Patient("P2", arrival_tick=1, severity=3, nominal_duration=2, actual_duration=2),
    )

    greedy_res = run_simulation(config, patients, GreedyPlanner())
    expectimax_res = run_simulation(config, patients, ExpectimaxPlanner(depth=2))

    # Expectimax no ocupa el último Doctor en t=0 con Gravedad 1 (reserva Buffer)
    assert expectimax_res.snapshots[0].busy_boxes == 0
    assert expectimax_res.snapshots[0].used_doctors == 0
    # Gravedad 3 se atiende sin espera con Expectimax, mientras Greedy la hace esperar
    assert expectimax_res.wait_ticks_by_severity[3] == 0
    assert greedy_res.wait_ticks_by_severity[3] > 0
    assert expectimax_res.total_cost < greedy_res.total_cost


def test_expectimax_reserves_buffer_for_unforeseen_severity_2_and_beats_greedy() -> None:
    """Ante llegadas imprevistas de Gravedad 2 tras Gravedad 1, Expectimax reserva Buffer y reduce el coste."""
    # 1 Quirófano, 2 Boxes y 2 Doctores: con 2 Pacientes de Gravedad 1 en t=0,
    # Greedy ocupa ambos Boxes y deja sin Buffer al Paciente de Gravedad 2 que llega en t=1.
    config = HospitalConfig(
        operating_rooms=1,
        boxes=2,
        doctors=2,
        doctors_per_operating_room=1,
        shift_ticks=8,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=CostWeights(),
    )
    patients = (
        Patient("P1", arrival_tick=0, severity=1, nominal_duration=3, actual_duration=3),
        Patient("P2", arrival_tick=0, severity=1, nominal_duration=3, actual_duration=3),
        Patient("P3", arrival_tick=1, severity=2, nominal_duration=2, actual_duration=2),
    )

    greedy_res = run_simulation(config, patients, GreedyPlanner())
    expectimax_res = run_simulation(config, patients, ExpectimaxPlanner(depth=2))

    # Expectimax deja al menos 1 Box + Doctor libre en t=0
    assert expectimax_res.snapshots[0].busy_boxes <= 1
    assert expectimax_res.wait_ticks_by_severity[2] == 0
    assert greedy_res.wait_ticks_by_severity[2] > 0
    assert expectimax_res.total_cost < greedy_res.total_cost


def test_expectimax_chance_arrival_probabilities_drive_emergent_buffer_without_buffer_penalty() -> None:
    """Incluso con penalización de Buffer en 0, las probabilidades de llegada inducen reserva emergente."""
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=1,
        shift_ticks=6,
        buffer_target=BufferTarget(min_free_operating_rooms=0, min_free_boxes=0),
        cost_weights=CostWeights(
            buffer_operating_room_penalty=0.0,
            buffer_box_penalty=0.0,
        ),
    )
    state = HospitalState(
        tick=0,
        operating_room_remaining=(),
        box_remaining=(),
        waiting_severity_3=0,
        waiting_severity_2=0,
        waiting_severity_1=1,
    )

    # Con riesgo de llegada de Gravedad 3, Expectimax reserva el Doctor
    risk_aware = ExpectimaxPlanner(
        depth=2,
        arrival_prob_severity_3=0.30,
        arrival_prob_severity_2=0.25,
    )
    action_with_risk = risk_aware.choose_action(state, config)
    assert action_with_risk.admit_severity_1 == 0

    # Sin riesgo de llegadas urgentes ni penalización de Buffer, admite Gravedad 1 inmediatamente
    no_risk = ExpectimaxPlanner(
        depth=2,
        arrival_prob_severity_3=0.0,
        arrival_prob_severity_2=0.0,
    )
    action_no_risk = no_risk.choose_action(state, config)
    assert action_no_risk.admit_severity_1 == 1


def test_expectimax_depth_controls_search_effort_and_duration_probs_affect_decisions() -> None:
    """Aumentar la profundidad evalúa más nodos y las probabilidades de duración influyen en la decisión."""
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=1,
        shift_ticks=6,
        buffer_target=BufferTarget(min_free_operating_rooms=0, min_free_boxes=0),
        cost_weights=CostWeights(
            buffer_operating_room_penalty=0.0,
            buffer_box_penalty=0.0,
        ),
    )
    state = HospitalState(
        tick=0,
        operating_room_remaining=(),
        box_remaining=(),
        waiting_severity_3=0,
        waiting_severity_2=0,
        waiting_severity_1=1,
    )

    shallow = ExpectimaxPlanner(depth=1)
    deep = ExpectimaxPlanner(depth=2)
    shallow.choose_action(state, config)
    deep.choose_action(state, config)
    assert deep.last_nodes_evaluated > shallow.last_nodes_evaluated
    assert deep.last_decision_time_seconds >= 0.0

    # Cerca del cierre (quedan 2 ticks, duración nominal G1=2):
    # - Si duración es siempre corta (100% corta), iniciar ahora termina dentro de la Jornada (coste 0 vs cierre 5+2=7).
    # - Si duración es siempre prolongada (100% prolongada), iniciar ahora genera horas extra (+5)
    #   además de bloquear el Doctor ante posibles llegadas urgentes.
    near_close_state = HospitalState(
        tick=4,
        operating_room_remaining=(),
        box_remaining=(),
        waiting_severity_3=0,
        waiting_severity_2=0,
        waiting_severity_1=1,
    )
    short_planner = ExpectimaxPlanner(
        depth=2,
        duration_probs=(1.0, 0.0, 0.0),
        arrival_prob_severity_3=0.10,
        arrival_prob_severity_2=0.10,
    )
    prolonged_planner = ExpectimaxPlanner(
        depth=2,
        duration_probs=(0.0, 0.0, 1.0),
        arrival_prob_severity_3=0.10,
        arrival_prob_severity_2=0.10,
    )
    assert short_planner.choose_action(near_close_state, config).admit_severity_1 == 1
    assert prolonged_planner.choose_action(near_close_state, config).admit_severity_1 == 0


def test_expectimax_rejects_nan_duration_prob_and_admits_box_patient_when_or_full_until_close() -> None:
    """Rechaza NaN en probabilidades y no bloquea Doctores libres si el Quirófano está ocupado hasta el cierre."""
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        DurationVariationProbs(short=float("nan"), nominal=0.6, prolonged=0.4)

    # 1 Quirófano ocupado hasta el cierre (rem=4, quedan 3 ticks), 1 Box libre, 2 Doctores (1 libre).
    # En cola hay 1 Paciente de Gravedad 3 (no cabe en Quirófano antes del cierre) y 1 de Gravedad 2
    # (sí cabe en el Box libre con el Doctor libre y ahorra espera/cierre).
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=2,
        doctors_per_operating_room=1,
        shift_ticks=4,
        buffer_target=BufferTarget(min_free_operating_rooms=0, min_free_boxes=0),
        cost_weights=CostWeights(
            buffer_operating_room_penalty=0.0,
            buffer_box_penalty=0.0,
        ),
    )
    state = HospitalState(
        tick=1,
        operating_room_remaining=(4,),
        box_remaining=(),
        waiting_severity_3=1,
        waiting_severity_2=1,
        waiting_severity_1=0,
    )

    planner = ExpectimaxPlanner(
        depth=1,
        duration_probs=(0.0, 1.0, 0.0),
        arrival_prob_severity_3=0.0,
        arrival_prob_severity_2=0.0,
    )
    action = planner.choose_action(state, config)
    assert action.admit_severity_3 == 0
    assert action.admit_severity_2 == 1
