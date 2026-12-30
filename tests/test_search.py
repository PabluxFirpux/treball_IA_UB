"""Tests de búsqueda determinista (UCS y A*) en costuras `plan_offline` y `run_simulation`."""

from __future__ import annotations

import pytest

from hospital_planner import (
    Action,
    AStarPlanner,
    BufferTarget,
    CostWeights,
    HospitalConfig,
    HospitalState,
    Patient,
    Scenario,
    UCSPlanner,
    generate_scenario,
    plan_offline,
    run_simulation,
)


class _ReplayPlanner:
    """Política auxiliar de test que reproduce una secuencia fija de acciones."""

    def __init__(self, actions: tuple[Action, ...]) -> None:
        self._actions = actions

    @property
    def name(self) -> str:
        return "replay"

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        return self._actions[state.tick]


def test_plan_offline_ucs_and_astar_find_exact_optimal_cost() -> None:
    """UCS y A* encuentran el mismo coste óptimo exacto en un escenario determinista verificable."""
    # Escenario manual verificable:
    # 1 Quirófano, 1 Box, 2 Doctores, shift_ticks=3, Buffer=(1, 1).
    # P1 (t=0, G3, dur=4), P2 (t=0, G3, dur=2), P3 (t=0, G1, dur=2).
    # - Si admitimos P1 en t=0 (Quirófano restante=4 -> horas extra +100) y P3 en t=0
    #   (Box restante=2 -> Buffer Box 2*3=6):
    #   P2 espera 3 ticks (3*50=150) + no atendido (+100); Buffer Quirófano 3*8=24 -> Total = 380.0.
    # - Si NO admitimos P3: P3 espera 3 ticks (3*1=3) + no atendido (+5) = 8 > 6 (peor).
    # - Si NO admitimos P1: P1 y P2 esperan 3 ticks (300) + 2 no atendidos (200) = 500 > 374 (peor).
    # Por tanto el óptimo determinista exacto es 380.0.
    config = HospitalConfig(
        operating_rooms=1,
        boxes=1,
        doctors=2,
        doctors_per_operating_room=1,
        shift_ticks=3,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        cost_weights=CostWeights(),
    )
    scenario = Scenario(
        name="manual_exacto",
        config=config,
        patients=(
            Patient("P1", arrival_tick=0, severity=3, nominal_duration=4),
            Patient("P2", arrival_tick=0, severity=3, nominal_duration=2),
            Patient("P3", arrival_tick=0, severity=1, nominal_duration=2),
        ),
    )

    ucs_res = plan_offline(scenario, config, use_heuristic=False)
    astar_res = plan_offline(scenario, config, use_heuristic=True)

    assert ucs_res.algorithm == "ucs"
    assert astar_res.algorithm == "astar"
    assert ucs_res.total_cost == pytest.approx(380.0)
    assert astar_res.total_cost == pytest.approx(380.0)
    assert len(ucs_res.actions) == config.shift_ticks
    assert len(astar_res.actions) == config.shift_ticks
    assert ucs_res.nodes_expanded >= 1
    assert astar_res.nodes_expanded >= 1
    assert astar_res.nodes_expanded <= ucs_res.nodes_expanded
    assert ucs_res.elapsed_seconds >= 0.0
    assert astar_res.elapsed_seconds >= 0.0


def test_plan_offline_astar_matches_ucs_is_admissible_and_expands_fewer_nodes() -> None:
    """A* iguala el coste óptimo de UCS, es admisible en todo el camino y expande menos nodos."""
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
        Patient("P1", arrival_tick=0, severity=1, nominal_duration=3),
        Patient("P2", arrival_tick=0, severity=1, nominal_duration=2),
        Patient("P3", arrival_tick=1, severity=3, nominal_duration=3),
        Patient("P4", arrival_tick=1, severity=2, nominal_duration=2),
        Patient("P5", arrival_tick=2, severity=3, nominal_duration=3),
        Patient("P6", arrival_tick=3, severity=2, nominal_duration=2),
        Patient("P7", arrival_tick=4, severity=1, nominal_duration=2),
    )
    scenario = Scenario(name="saturado_det", config=config, patients=patients)

    ucs_res = plan_offline(scenario, config, use_heuristic=False)
    astar_res = plan_offline(scenario, config, use_heuristic=True)

    # 1. Optimalidad exacta: A* y UCS obtienen el mismo coste mínimo
    assert astar_res.total_cost == pytest.approx(ucs_res.total_cost)

    # 2. Eficiencia: A* expande estrictamente menos nodos que UCS en escenario saturado
    assert astar_res.nodes_expanded < ucs_res.nodes_expanded

    # 3. Admisibilidad: en cada paso del camino óptimo, 0 <= h(n) <= coste_optimo_restante
    assert len(astar_res.path_estimates) == config.shift_ticks + 1
    for step in astar_res.path_estimates:
        remaining_optimal = astar_res.total_cost - step.g_cost
        assert step.h_cost >= 0.0
        assert step.h_cost <= remaining_optimal + 1e-9
    assert astar_res.path_estimates[-1].h_cost == pytest.approx(0.0)
    assert astar_res.path_estimates[0].h_cost > 0.0

    # 4. Coherencia exacta con el simulador `run_simulation` al reproducir las acciones óptimas
    sim_res = run_simulation(config, patients, _ReplayPlanner(astar_res.actions))
    assert sim_res.total_cost == pytest.approx(astar_res.total_cost)


@pytest.mark.parametrize(
    ("config", "patients"),
    [
        # Caso 1: 0 Quirófanos (Gravedad 3 inevitablemente no atendida)
        (
            HospitalConfig(operating_rooms=0, boxes=1, doctors=1, shift_ticks=4),
            (
                Patient("P1", arrival_tick=0, severity=3, nominal_duration=2),
                Patient("P2", arrival_tick=1, severity=2, nominal_duration=2),
            ),
        ),
        # Caso 2: 2 Doctores por Quirófano y competencia de Doctores con Boxes
        (
            HospitalConfig(
                operating_rooms=2,
                boxes=2,
                doctors=3,
                doctors_per_operating_room=2,
                shift_ticks=6,
            ),
            (
                Patient("P1", arrival_tick=0, severity=3, nominal_duration=3),
                Patient("P2", arrival_tick=0, severity=2, nominal_duration=2),
                Patient("P3", arrival_tick=1, severity=3, nominal_duration=2),
                Patient("P4", arrival_tick=2, severity=1, nominal_duration=2),
            ),
        ),
        # Caso 3: Pesos personalizados no estándar (penalización de Buffer muy alta)
        (
            HospitalConfig(
                operating_rooms=2,
                boxes=2,
                doctors=3,
                shift_ticks=5,
                cost_weights=CostWeights(
                    wait_severity_3=10.0,
                    wait_severity_2=5.0,
                    wait_severity_1=2.0,
                    buffer_operating_room_penalty=40.0,
                    buffer_box_penalty=20.0,
                    closing_severity_3=50.0,
                    closing_severity_2=15.0,
                    closing_severity_1=3.0,
                ),
            ),
            (
                Patient("P1", arrival_tick=0, severity=3, nominal_duration=2),
                Patient("P2", arrival_tick=0, severity=1, nominal_duration=2),
                Patient("P3", arrival_tick=1, severity=2, nominal_duration=2),
            ),
        ),
    ],
)
def test_plan_offline_admissibility_and_optimality_across_edge_cases(
    config: HospitalConfig,
    patients: tuple[Patient, ...],
) -> None:
    """Admisibilidad y optimalidad se cumplen con 0 capacidad, multi-Doctor y pesos arbitrarios."""
    ucs_res = plan_offline(patients, config, use_heuristic=False)
    astar_res = plan_offline(patients, config, use_heuristic=True)

    assert astar_res.total_cost == pytest.approx(ucs_res.total_cost)
    assert astar_res.nodes_expanded <= ucs_res.nodes_expanded

    for step in astar_res.path_estimates:
        remaining_optimal = astar_res.total_cost - step.g_cost
        assert 0.0 <= step.h_cost <= remaining_optimal + 1e-9

    sim_res = run_simulation(config, patients, _ReplayPlanner(astar_res.actions))
    assert sim_res.total_cost == pytest.approx(astar_res.total_cost)


def test_plan_offline_canonical_representation_avoids_symmetric_room_explosion() -> None:
    """Con múltiples Quirófanos y Boxes idénticos, la representación canónica mantiene la búsqueda acotada."""
    # 3 Quirófanos idénticos y 4 Boxes idénticos: sin representación canónica,
    # elegir qué Quirófano o Box físico ocupar multiplicaría los estados por 3! * 4! = 144.
    config = HospitalConfig(
        operating_rooms=3,
        boxes=4,
        doctors=7,
        shift_ticks=6,
        buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
    )
    patients = (
        Patient("P1", arrival_tick=0, severity=3, nominal_duration=3),
        Patient("P2", arrival_tick=0, severity=2, nominal_duration=2),
        Patient("P3", arrival_tick=0, severity=1, nominal_duration=2),
        Patient("P4", arrival_tick=1, severity=3, nominal_duration=2),
        Patient("P5", arrival_tick=1, severity=2, nominal_duration=2),
        Patient("P6", arrival_tick=2, severity=1, nominal_duration=2),
    )

    ucs_res = plan_offline(patients, config, use_heuristic=False)
    astar_res = plan_offline(patients, config, use_heuristic=True)

    assert astar_res.total_cost == pytest.approx(ucs_res.total_cost)
    assert astar_res.nodes_expanded <= ucs_res.nodes_expanded
    # Con estado canónico, el número de nodos expandidos permanece muy reducido
    assert astar_res.nodes_expanded < 200


def test_receding_horizon_astar_and_ucs_respect_all_invariants_and_non_preemption() -> None:
    """`astar` y `ucs` en horizonte deslizante respetan Quirófanos, Boxes, Doctores y no-expulsión."""
    scenario = generate_scenario(
        profile="oleada_urgencias",
        seed=7,
        config=HospitalConfig(
            operating_rooms=2,
            boxes=3,
            doctors=4,
            doctors_per_operating_room=2,
            shift_ticks=14,
            buffer_target=BufferTarget(min_free_operating_rooms=1, min_free_boxes=1),
        ),
    )

    ucs_planner = UCSPlanner(horizon=3)
    astar_planner = AStarPlanner(horizon=3)

    ucs_sim = run_simulation(scenario.config, scenario.patients, ucs_planner)
    astar_sim = run_simulation(scenario.config, scenario.patients, astar_planner)

    assert ucs_sim.policy_name == "ucs"
    assert astar_sim.policy_name == "astar"
    assert astar_planner.total_nodes_expanded <= ucs_planner.total_nodes_expanded

    patients_by_id = {p.patient_id: p for p in scenario.patients}
    for sim_result in (ucs_sim, astar_sim):
        # Invariantes de capacidad física en todos los ticks
        for snap in sim_result.snapshots:
            assert snap.busy_operating_rooms <= scenario.config.operating_rooms
            assert snap.busy_boxes <= scenario.config.boxes
            assert snap.used_doctors <= scenario.config.doctors
            expected_doctors = (
                snap.busy_operating_rooms * scenario.config.doctors_per_operating_room
                + snap.busy_boxes * scenario.config.doctors_per_box
            )
            assert snap.used_doctors == expected_doctors

        # Invariantes de enrutamiento por Gravedad y no-expulsión con duración real
        for rec in sim_result.assignments:
            patient = patients_by_id[rec.patient_id]
            if rec.severity == 3:
                assert rec.resource_kind == "operating_room"
            else:
                assert rec.resource_kind == "box"
            assert rec.start_tick >= patient.arrival_tick
            assert rec.end_tick - rec.start_tick == patient.effective_actual_duration


def test_receding_horizon_planners_reject_invalid_horizon() -> None:
    """Un horizonte menor que 1 debe lanzar ValueError."""
    with pytest.raises(ValueError, match="horizon"):
        AStarPlanner(horizon=0)
    with pytest.raises(ValueError, match="horizon"):
        UCSPlanner(horizon=-2)


