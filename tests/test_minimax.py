"""Tests del planificador Minimax con poda Alfa-Beta en `run_simulation` y `choose_action`."""

from __future__ import annotations

import pytest

from hospital_planner import (
    BufferTarget,
    CostWeights,
    GreedyPlanner,
    HospitalConfig,
    HospitalState,
    MinimaxPlanner,
    Patient,
    generate_scenario,
    run_simulation,
)


def test_minimax_respects_all_resource_invariants_and_records_metrics() -> None:
    """Minimax respeta Quirófanos, Boxes, Doctores, no-expulsión y registra métricas."""
    config = HospitalConfig(
        operating_rooms=2,
        boxes=3,
        doctors=4,
        doctors_per_operating_room=2,
        shift_ticks=12,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
    )
    scenario = generate_scenario(
        profile="oleada_urgencias",
        seed=7,
        config=config,
    )

    planner = MinimaxPlanner(depth=2, adversary_budget=1, use_alpha_beta=True)
    result = run_simulation(config, scenario.patients, planner)

    assert result.policy_name == "minimax"
    assert planner.decisions_made == config.shift_ticks
    assert planner.total_nodes_evaluated > 0
    assert planner.total_alpha_beta_prunes >= 0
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


def test_minimax_validates_depth_and_adversary_budget() -> None:
    """Minimax rechaza profundidad < 1 o presupuesto adversarial negativo."""
    with pytest.raises(ValueError, match="depth"):
        MinimaxPlanner(depth=0)

    with pytest.raises(ValueError, match="adversary_budget"):
        MinimaxPlanner(adversary_budget=-1)


def test_minimax_protects_buffer_against_worst_case_severity_3_and_beats_greedy() -> None:
    """Ante una llegada crítica imprevista tras Gravedad 1, Minimax protege el Buffer y supera a Greedy."""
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
    minimax_res = run_simulation(
        config,
        patients,
        MinimaxPlanner(depth=2, adversary_budget=1, use_alpha_beta=True),
    )

    # Minimax no ocupa el último Doctor en t=0 con Gravedad 1
    assert minimax_res.snapshots[0].busy_boxes == 0
    assert minimax_res.snapshots[0].used_doctors == 0
    # Gravedad 3 entra sin espera en t=1 con Minimax, mientras Greedy la bloquea
    assert minimax_res.wait_ticks_by_severity[3] == 0
    assert greedy_res.wait_ticks_by_severity[3] > 0
    assert minimax_res.total_cost < greedy_res.total_cost


def test_minimax_adversary_budget_controls_defensive_buffer_and_prolongation() -> None:
    """`adversary_budget` induce reserva de Buffer sin penalización explícita y modela prolongaciones."""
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

    # Sin presupuesto adversarial ni penalización de Buffer, admite Gravedad 1 de inmediato
    no_adversary = MinimaxPlanner(depth=2, adversary_budget=0)
    assert no_adversary.choose_action(state, config).admit_severity_1 == 1

    # Con presupuesto adversarial >= 1, anticipa llegada de Gravedad 3 y reserva el Doctor
    with_adversary = MinimaxPlanner(depth=2, adversary_budget=1)
    assert with_adversary.choose_action(state, config).admit_severity_1 == 0
    assert with_adversary.last_root_utility < no_adversary.last_root_utility

    # En el último tick (sin nuevas llegadas posibles), el adversario con budget=1 prolonga
    # una atención de duración nominal 1 causando horas extra (coste 5 -> utilidad -5.0 vs 0.0)
    last_tick_state = HospitalState(
        tick=5,
        operating_room_remaining=(),
        box_remaining=(),
        waiting_severity_3=0,
        waiting_severity_2=0,
        waiting_severity_1=1,
    )
    p_no_adv = MinimaxPlanner(
        depth=1,
        adversary_budget=0,
        nominal_durations={3: 4, 2: 3, 1: 1},
    )
    p_adv = MinimaxPlanner(
        depth=1,
        adversary_budget=1,
        nominal_durations={3: 4, 2: 3, 1: 1},
    )
    assert p_no_adv.choose_action(last_tick_state, config).admit_severity_1 == 1
    assert p_no_adv.last_root_utility == pytest.approx(0.0)
    assert p_adv.choose_action(last_tick_state, config).admit_severity_1 == 1
    assert p_adv.last_root_utility == pytest.approx(-5.0)


@pytest.mark.parametrize(
    ("depth", "budget"),
    [(1, 1), (2, 1), (2, 2)],
)
def test_minimax_alpha_beta_matches_unpruned_decision_and_utility_with_fewer_nodes(
    depth: int,
    budget: int,
) -> None:
    """Minimax con Alfa-Beta devuelve exactamente la misma acción y utilidad evaluando menos nodos."""
    config = HospitalConfig(
        operating_rooms=2,
        boxes=3,
        doctors=4,
        doctors_per_operating_room=1,
        shift_ticks=12,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
    )
    states = (
        HospitalState(
            tick=1,
            operating_room_remaining=(2,),
            box_remaining=(1,),
            waiting_severity_3=1,
            waiting_severity_2=2,
            waiting_severity_1=2,
        ),
        HospitalState(
            tick=4,
            operating_room_remaining=(),
            box_remaining=(2, 3),
            waiting_severity_3=1,
            waiting_severity_2=1,
            waiting_severity_1=2,
        ),
        HospitalState(
            tick=10,
            operating_room_remaining=(3,),
            box_remaining=(1,),
            waiting_severity_3=1,
            waiting_severity_2=1,
            waiting_severity_1=1,
        ),
    )

    ab_planner = MinimaxPlanner(depth=depth, adversary_budget=budget, use_alpha_beta=True)
    plain_planner = MinimaxPlanner(depth=depth, adversary_budget=budget, use_alpha_beta=False)

    for state in states:
        ab_action = ab_planner.choose_action(state, config)
        plain_action = plain_planner.choose_action(state, config)

        assert ab_action == plain_action
        assert ab_planner.last_root_utility == pytest.approx(plain_planner.last_root_utility)
        assert ab_planner.last_nodes_evaluated <= plain_planner.last_nodes_evaluated
        assert plain_planner.last_alpha_beta_prunes == 0

    assert ab_planner.total_alpha_beta_prunes > 0
    assert ab_planner.total_nodes_evaluated < plain_planner.total_nodes_evaluated


def test_minimax_alpha_beta_full_simulation_equivalence_and_pruning_gain() -> None:
    """En una Jornada completa, Alfa-Beta reproduce el mismo resultado con significativamente menos nodos."""
    config = HospitalConfig(
        operating_rooms=2,
        boxes=3,
        doctors=4,
        doctors_per_operating_room=1,
        shift_ticks=12,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
    )
    scenario = generate_scenario(
        profile="oleada_urgencias",
        seed=5,
        config=config,
    )

    ab_planner = MinimaxPlanner(depth=2, adversary_budget=1, use_alpha_beta=True)
    plain_planner = MinimaxPlanner(depth=2, adversary_budget=1, use_alpha_beta=False)

    ab_result = run_simulation(config, scenario.patients, ab_planner)
    plain_result = run_simulation(config, scenario.patients, plain_planner)

    assert ab_result.total_cost == pytest.approx(plain_result.total_cost)
    assert ab_result.assignments == plain_result.assignments
    assert ab_result.snapshots == plain_result.snapshots
    assert ab_result.wait_ticks_by_severity == plain_result.wait_ticks_by_severity
    assert plain_planner.total_alpha_beta_prunes == 0
    assert ab_planner.total_alpha_beta_prunes > 0
    assert ab_planner.total_nodes_evaluated < plain_planner.total_nodes_evaluated


def test_minimax_reports_exact_root_utility_even_when_queues_are_empty() -> None:
    """Con colas vacías pero salas activas rompiendo Buffer, `last_root_utility` refleja el coste real."""
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=1,
        shift_ticks=4,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=CostWeights(
            buffer_operating_room_penalty=8.0,
            buffer_box_penalty=3.0,
        ),
    )
    # Último tick (t=3), 1 Quirófano ocupado con rem=1 y colas vacías:
    # rompe ambos Buffers (8 + 3 = 11); con budget=0 acaba en cierre sin horas extra -> utilidad -11.0.
    state = HospitalState(
        tick=3,
        operating_room_remaining=(1,),
        box_remaining=(),
        waiting_severity_3=0,
        waiting_severity_2=0,
        waiting_severity_1=0,
    )
    planner = MinimaxPlanner(depth=1, adversary_budget=0)
    action = planner.choose_action(state, config)

    assert action.admit_severity_3 == 0
    assert action.admit_severity_2 == 0
    assert action.admit_severity_1 == 0
    assert planner.last_root_utility == pytest.approx(-11.0)
