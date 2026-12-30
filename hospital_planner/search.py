"""Búsqueda determinista (UCS y A*) con estado canónico y heurística admisible.

Proporciona:
- `plan_offline(scenario, config, use_heuristic=True|False)` para planificación
  determinista óptima sobre toda la Jornada.
- `UCSPlanner` y `AStarPlanner` para ejecución en modo horizonte deslizante
  (*receding horizon*) dentro de `run_simulation`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import heapq
import time
from typing import Literal, NamedTuple, Protocol

from hospital_planner.cost import buffer_step_cost, closing_penalty, waiting_step_cost
from hospital_planner.models import (
    Action,
    HospitalConfig,
    HospitalState,
    Patient,
    Scenario,
    Severity,
)

SearchAlgorithm = Literal["ucs", "astar"]

DEFAULT_NOMINAL_DURATIONS: dict[Severity, int] = {3: 4, 2: 3, 1: 2}


@dataclass(frozen=True)
class PathEstimate:
    """Estimación acumulada y heurística en un tick del camino óptimo."""

    tick: int
    g_cost: float
    h_cost: float


@dataclass(frozen=True)
class OfflinePlanResult:
    """Resultado de la búsqueda determinista offline mediante UCS o A*."""

    algorithm: SearchAlgorithm
    total_cost: float
    actions: tuple[Action, ...]
    nodes_expanded: int
    nodes_generated: int
    elapsed_seconds: float
    path_estimates: tuple[PathEstimate, ...]


class _PatientDemand(NamedTuple):
    """Demanda de un Paciente pendiente: tick efectivo de disponibilidad y duración."""

    effective_tick: int
    duration: int


class _BoxSlot(NamedTuple):
    """Box ocupado representado canónicamente por tiempo restante y Gravedad."""

    remaining: int
    severity: Severity


@dataclass(frozen=True)
class _SearchState:
    """Estado canónico de búsqueda con Quirófanos y Boxes ordenados."""

    tick: int
    operating_room_remaining: tuple[int, ...]
    box_remaining: tuple[_BoxSlot, ...]
    waiting_3: int
    waiting_2: int
    waiting_1: int

    def waiting_count(self, severity: Severity) -> int:
        if severity == 3:
            return self.waiting_3
        if severity == 2:
            return self.waiting_2
        return self.waiting_1

    def free_operating_rooms(self, config: HospitalConfig) -> int:
        return config.operating_rooms - len(self.operating_room_remaining)

    def free_boxes(self, config: HospitalConfig) -> int:
        return config.boxes - len(self.box_remaining)

    def free_doctors(self, config: HospitalConfig) -> int:
        used = (
            len(self.operating_room_remaining) * config.doctors_per_operating_room
            + len(self.box_remaining) * config.doctors_per_box
        )
        return config.doctors - used


class _DemandModel(Protocol):
    """Proveedor interno de duraciones de admisión, llegadas y demanda restante."""

    def arrivals_at(self, severity: Severity, tick: int) -> int: ...

    def admitted_durations(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
        admit_count: int,
    ) -> tuple[int, ...]: ...

    def remaining_demands(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
    ) -> tuple[_PatientDemand, ...]: ...


@dataclass(frozen=True)
class _SeveritySchedule:
    """Llegadas deterministas ordenadas FIFO para un nivel de Gravedad."""

    arrivals: tuple[_PatientDemand, ...]
    arrivals_at_tick: tuple[int, ...]
    arrived_by_tick: tuple[int, ...]


class _OfflineDemandModel:
    """Modelo determinista de llegadas y duraciones exactas conocidas offline."""

    def __init__(self, patients: Sequence[Patient], shift_ticks: int) -> None:
        by_sev: dict[Severity, list[_PatientDemand]] = {3: [], 2: [], 1: []}
        for patient in patients:
            if patient.arrival_tick < shift_ticks:
                by_sev[patient.severity].append(
                    _PatientDemand(patient.arrival_tick, patient.nominal_duration)
                )

        self._by_severity: dict[Severity, _SeveritySchedule] = {}
        for sev in (3, 2, 1):
            # Orden estable por Hora de llegada para coincidir con el orden FIFO del simulador
            ordered = sorted(by_sev[sev], key=lambda item: item.effective_tick)
            at_tick = [0] * shift_ticks
            for item in ordered:
                at_tick[item.effective_tick] += 1
            by_tick: list[int] = []
            running = 0
            for count in at_tick:
                running += count
                by_tick.append(running)
            self._by_severity[sev] = _SeveritySchedule(
                arrivals=tuple(ordered),
                arrivals_at_tick=tuple(at_tick),
                arrived_by_tick=tuple(by_tick),
            )

    def arrivals_at(self, severity: Severity, tick: int) -> int:
        return self._by_severity[severity].arrivals_at_tick[tick]

    def admitted_durations(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
        admit_count: int,
    ) -> tuple[int, ...]:
        if admit_count == 0:
            return ()
        sched = self._by_severity[severity]
        admitted_before = sched.arrived_by_tick[tick] - waiting_now
        return tuple(
            item.duration
            for item in sched.arrivals[admitted_before : admitted_before + admit_count]
        )

    def remaining_demands(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
    ) -> tuple[_PatientDemand, ...]:
        sched = self._by_severity[severity]
        admitted_before = sched.arrived_by_tick[tick] - waiting_now
        return tuple(
            _PatientDemand(
                effective_tick=tick if item.effective_tick <= tick else item.effective_tick,
                duration=item.duration,
            )
            for item in sched.arrivals[admitted_before:]
        )


class _OnlineDemandModel:
    """Modelo determinista sin llegadas futuras conocidas para horizonte deslizante."""

    def __init__(self, nominal_durations: Mapping[Severity, int]) -> None:
        self._nominal_durations = nominal_durations

    def arrivals_at(self, severity: Severity, tick: int) -> int:
        return 0

    def admitted_durations(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
        admit_count: int,
    ) -> tuple[int, ...]:
        return (self._nominal_durations[severity],) * admit_count

    def remaining_demands(
        self,
        severity: Severity,
        tick: int,
        waiting_now: int,
    ) -> tuple[_PatientDemand, ...]:
        return (_PatientDemand(tick, self._nominal_durations[severity]),) * waiting_now


@dataclass(frozen=True)
class _SearchContext:
    """Contexto compartido por la transición, la heurística y el bucle de búsqueda."""

    config: HospitalConfig
    end_tick: int
    apply_closing: bool
    use_heuristic: bool
    demand_model: _DemandModel


@dataclass(frozen=True)
class _BestFirstOutcome:
    """Resultado interno de ejecutar búsqueda best-first (UCS o A*)."""

    goal_state: _SearchState
    goal_cost: float
    nodes_expanded: int
    nodes_generated: int
    best_g: dict[_SearchState, float]
    parent_map: dict[_SearchState, tuple[_SearchState, Action]]
    h_cache: dict[_SearchState, float]


def _generate_valid_actions(
    state: _SearchState,
    config: HospitalConfig,
) -> list[Action]:
    """Genera todas las acciones factibles de admisión respetando capacidades físicas."""
    free_or = state.free_operating_rooms(config)
    free_boxes = state.free_boxes(config)
    free_doctors = state.free_doctors(config)

    max_a3 = min(
        state.waiting_3,
        free_or,
        free_doctors // config.doctors_per_operating_room,
    )

    actions: list[Action] = []
    for a3 in range(max_a3 + 1):
        docs_after_3 = free_doctors - a3 * config.doctors_per_operating_room
        max_boxes_by_docs = docs_after_3 // config.doctors_per_box
        max_a2 = min(state.waiting_2, free_boxes, max_boxes_by_docs)
        for a2 in range(max_a2 + 1):
            rem_boxes = free_boxes - a2
            rem_box_docs = (
                docs_after_3 - a2 * config.doctors_per_box
            ) // config.doctors_per_box
            max_a1 = min(state.waiting_1, rem_boxes, rem_box_docs)
            for a1 in range(max_a1 + 1):
                actions.append(
                    Action(
                        admit_severity_3=a3,
                        admit_severity_2=a2,
                        admit_severity_1=a1,
                    )
                )
    return actions


def _fifo_resource_lower_bound(
    demands: Sequence[_PatientDemand],
    busy_remaining: Sequence[int],
    capacity: int,
    current_tick: int,
    end_tick: int,
    wait_weight: float,
    closing_weight: float,
) -> float:
    """Cota inferior exacta de espera y cierre en recursos idénticos bajo orden FIFO."""
    if not demands:
        return 0.0

    if capacity <= 0:
        return sum(
            (end_tick - demand.effective_tick) * wait_weight + closing_weight
            for demand in demands
        )

    free_now = max(0, capacity - len(busy_remaining))
    ready: list[int] = [current_tick] * free_now + [
        current_tick + rem for rem in busy_remaining
    ]
    heapq.heapify(ready)

    lb = 0.0
    for demand in demands:
        avail = heapq.heappop(ready)
        start = avail if avail > demand.effective_tick else demand.effective_tick
        if start >= end_tick:
            lb += (end_tick - demand.effective_tick) * wait_weight + closing_weight
        else:
            lb += (start - demand.effective_tick) * wait_weight
            if start + demand.duration > end_tick:
                lb += closing_weight
        heapq.heappush(ready, start + demand.duration)
    return lb


def _admissible_heuristic(state: _SearchState, ctx: _SearchContext) -> float:
    """Calcula una heurística admisible `h(n)` de espera y cierre inevitables."""
    if not ctx.use_heuristic or state.tick >= ctx.end_tick:
        return 0.0

    config = ctx.config
    weights = config.cost_weights
    rem_ticks = ctx.end_tick - state.tick
    h = 0.0

    # 1. Penalización inevitable de horas extra para Quirófanos y Boxes ya ocupados (no expulsivo)
    if ctx.apply_closing:
        for rem in state.operating_room_remaining:
            if rem > rem_ticks:
                h += weights.closing_severity_3
        for slot in state.box_remaining:
            if slot.remaining > rem_ticks:
                h += weights.closing_weight(slot.severity)

    # 2. Cota inferior FIFO relajada por Gravedad (sin penalizaciones evitables de Buffer)
    cap_or = min(
        config.operating_rooms,
        config.doctors // config.doctors_per_operating_room,
    )
    cap_box = min(
        config.boxes,
        config.doctors // config.doctors_per_box,
    )
    all_box_rem = tuple(slot.remaining for slot in state.box_remaining)

    resource_specs: tuple[tuple[Severity, Sequence[int], int], ...] = (
        (3, state.operating_room_remaining, cap_or),
        (2, all_box_rem, cap_box),
        (1, all_box_rem, cap_box),
    )
    for sev, busy_rem, cap in resource_specs:
        h += _fifo_resource_lower_bound(
            demands=ctx.demand_model.remaining_demands(
                sev, state.tick, state.waiting_count(sev)
            ),
            busy_remaining=busy_rem,
            capacity=cap,
            current_tick=state.tick,
            end_tick=ctx.end_tick,
            wait_weight=weights.wait_weight(sev),
            closing_weight=weights.closing_weight(sev) if ctx.apply_closing else 0.0,
        )

    return h


def _step_search_state(
    state: _SearchState,
    action: Action,
    ctx: _SearchContext,
) -> tuple[_SearchState, float]:
    """Ejecuta una transición determinista de un tick devolviendo `(siguiente_estado, coste)`."""
    config = ctx.config
    tick = state.tick
    admitted_3 = ctx.demand_model.admitted_durations(
        3, tick, state.waiting_3, action.admit_severity_3
    )
    admitted_2 = ctx.demand_model.admitted_durations(
        2, tick, state.waiting_2, action.admit_severity_2
    )
    admitted_1 = ctx.demand_model.admitted_durations(
        1, tick, state.waiting_1, action.admit_severity_1
    )

    post_or = list(state.operating_room_remaining)
    post_or.extend(admitted_3)

    post_box = list(state.box_remaining)
    post_box.extend(_BoxSlot(dur, 2) for dur in admitted_2)
    post_box.extend(_BoxSlot(dur, 1) for dur in admitted_1)

    post_w3 = state.waiting_3 - action.admit_severity_3
    post_w2 = state.waiting_2 - action.admit_severity_2
    post_w1 = state.waiting_1 - action.admit_severity_1
    post_waiting: dict[Severity, int] = {3: post_w3, 2: post_w2, 1: post_w1}

    step_wait_cost, _ = waiting_step_cost(post_waiting, config.cost_weights)

    busy_or = len(post_or)
    busy_boxes = len(post_box)
    used_doctors = (
        busy_or * config.doctors_per_operating_room
        + busy_boxes * config.doctors_per_box
    )
    buf_eval = buffer_step_cost(
        free_operating_rooms=config.operating_rooms - busy_or,
        free_boxes=config.boxes - busy_boxes,
        free_doctors=config.doctors - used_doctors,
        config=config,
    )
    step_cost = step_wait_cost + buf_eval.total_cost

    # Avance del reloj (orden canónico para eliminar simetrías entre Quirófanos y Boxes idénticos)
    next_or = tuple(sorted(rem - 1 for rem in post_or if rem > 1))
    next_box = tuple(
        sorted(_BoxSlot(slot.remaining - 1, slot.severity) for slot in post_box if slot.remaining > 1)
    )
    next_tick = tick + 1

    if next_tick == ctx.end_tick:
        if ctx.apply_closing:
            overtime_by_sev: dict[Severity, int] = {
                3: len(next_or),
                2: sum(1 for slot in next_box if slot.severity == 2),
                1: sum(1 for slot in next_box if slot.severity == 1),
            }
            unatt_cost, over_cost = closing_penalty(
                unattended_by_severity=post_waiting,
                overtime_by_severity=overtime_by_sev,
                weights=config.cost_weights,
            )
            step_cost += unatt_cost + over_cost
        next_state = _SearchState(
            tick=next_tick,
            operating_room_remaining=next_or,
            box_remaining=next_box,
            waiting_3=post_w3,
            waiting_2=post_w2,
            waiting_1=post_w1,
        )
    else:
        next_state = _SearchState(
            tick=next_tick,
            operating_room_remaining=next_or,
            box_remaining=next_box,
            waiting_3=post_w3 + ctx.demand_model.arrivals_at(3, next_tick),
            waiting_2=post_w2 + ctx.demand_model.arrivals_at(2, next_tick),
            waiting_1=post_w1 + ctx.demand_model.arrivals_at(1, next_tick),
        )

    return next_state, step_cost


def _run_best_first_search(
    initial_state: _SearchState,
    ctx: _SearchContext,
) -> _BestFirstOutcome:
    """Ejecuta UCS (`use_heuristic=False`) o A* (`use_heuristic=True`) sobre estados canónicos."""
    h0 = _admissible_heuristic(initial_state, ctx)
    # Cola de prioridad: (f, -tick, tie_breaker, g, state)
    # Desempate por mayor tick favorece avanzar hacia la meta a igualdad de f.
    counter = 0
    frontier: list[tuple[float, int, int, float, _SearchState]] = [
        (h0, -initial_state.tick, counter, 0.0, initial_state)
    ]
    best_g: dict[_SearchState, float] = {initial_state: 0.0}
    parent_map: dict[_SearchState, tuple[_SearchState, Action]] = {}
    h_cache: dict[_SearchState, float] = {initial_state: h0}

    nodes_expanded = 0
    nodes_generated = 1
    goal_state: _SearchState | None = None
    goal_cost = 0.0

    while frontier:
        _, _, _, g_cost, state = heapq.heappop(frontier)
        if g_cost > best_g.get(state, float("inf")) + 1e-12:
            continue

        if state.tick == ctx.end_tick:
            goal_state = state
            goal_cost = g_cost
            break

        nodes_expanded += 1
        for action in _generate_valid_actions(state, ctx.config):
            next_state, step_cost = _step_search_state(state, action, ctx)
            tentative_g = g_cost + step_cost
            if tentative_g + 1e-12 < best_g.get(next_state, float("inf")):
                best_g[next_state] = tentative_g
                parent_map[next_state] = (state, action)
                if next_state not in h_cache:
                    h_cache[next_state] = _admissible_heuristic(next_state, ctx)
                counter += 1
                nodes_generated += 1
                f_cost = tentative_g + h_cache[next_state]
                heapq.heappush(
                    frontier,
                    (f_cost, -next_state.tick, counter, tentative_g, next_state),
                )

    assert goal_state is not None, "El espacio de búsqueda siempre contiene un plan factible"
    return _BestFirstOutcome(
        goal_state=goal_state,
        goal_cost=goal_cost,
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        best_g=best_g,
        parent_map=parent_map,
        h_cache=h_cache,
    )


def plan_offline(
    scenario: Scenario | Sequence[Patient],
    config: HospitalConfig | None = None,
    use_heuristic: bool = True,
) -> OfflinePlanResult:
    """Ejecuta búsqueda determinista óptima (A* o UCS) sobre toda la Jornada.

    Utiliza una representación canónica de Quirófanos y Boxes ocupados para
    evitar explorar permutaciones simétricas de Quirófanos y Boxes idénticos.
    """
    if isinstance(scenario, Scenario):
        effective_config = config if config is not None else scenario.config
        patients: Sequence[Patient] = scenario.patients
    else:
        if config is None:
            raise ValueError(
                "Debe proporcionar `config` cuando `scenario` es una secuencia de Pacientes"
            )
        effective_config = config
        patients = scenario

    seen_ids: set[str] = set()
    for patient in patients:
        if patient.patient_id in seen_ids:
            raise ValueError(
                f"Identificador de Paciente duplicado: {patient.patient_id}"
            )
        seen_ids.add(patient.patient_id)

    start_time = time.perf_counter()
    demand_model = _OfflineDemandModel(patients, effective_config.shift_ticks)
    ctx = _SearchContext(
        config=effective_config,
        end_tick=effective_config.shift_ticks,
        apply_closing=True,
        use_heuristic=use_heuristic,
        demand_model=demand_model,
    )

    initial_state = _SearchState(
        tick=0,
        operating_room_remaining=(),
        box_remaining=(),
        waiting_3=demand_model.arrivals_at(3, 0),
        waiting_2=demand_model.arrivals_at(2, 0),
        waiting_1=demand_model.arrivals_at(1, 0),
    )

    outcome = _run_best_first_search(initial_state, ctx)
    elapsed = time.perf_counter() - start_time

    actions_rev: list[Action] = []
    states_rev: list[_SearchState] = [outcome.goal_state]
    cursor = outcome.goal_state
    while cursor in outcome.parent_map:
        prev_state, action = outcome.parent_map[cursor]
        actions_rev.append(action)
        states_rev.append(prev_state)
        cursor = prev_state

    actions_rev.reverse()
    states_rev.reverse()
    path_estimates = tuple(
        PathEstimate(
            tick=st.tick,
            g_cost=outcome.best_g[st],
            h_cost=outcome.h_cache[st],
        )
        for st in states_rev
    )

    return OfflinePlanResult(
        algorithm="astar" if use_heuristic else "ucs",
        total_cost=outcome.goal_cost,
        actions=tuple(actions_rev),
        nodes_expanded=outcome.nodes_expanded,
        nodes_generated=outcome.nodes_generated,
        elapsed_seconds=elapsed,
        path_estimates=path_estimates,
    )


class _RecedingHorizonSearchPlanner:
    """Base común para políticas de búsqueda determinista por horizonte deslizante."""

    def __init__(
        self,
        *,
        use_heuristic: bool,
        horizon: int = 4,
        nominal_durations: Mapping[Severity, int] | None = None,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"`horizon` debe ser >= 1; recibido {horizon}")
        durations = (
            dict(DEFAULT_NOMINAL_DURATIONS)
            if nominal_durations is None
            else dict(nominal_durations)
        )
        for sev in (3, 2, 1):
            if sev not in durations or durations[sev] < 1:
                raise ValueError(
                    f"Duración nominal inválida para Gravedad {sev}: {durations.get(sev)}"
                )
        self._use_heuristic = use_heuristic
        self._horizon = horizon
        self._demand_model = _OnlineDemandModel(durations)
        self.total_nodes_expanded: int = 0
        self.total_planning_time_seconds: float = 0.0
        self.decisions_made: int = 0

    @property
    def horizon(self) -> int:
        """Horizonte de planificación en ticks."""
        return self._horizon

    @property
    def name(self) -> str:
        """Nombre identificativo de la política."""
        return "astar" if self._use_heuristic else "ucs"

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        """Planifica de forma óptima sobre el horizonte `[tick, min(shift_ticks, tick + H)]`."""
        start_time = time.perf_counter()
        self.decisions_made += 1

        if (
            state.waiting_severity_3 == 0
            and state.waiting_severity_2 == 0
            and state.waiting_severity_1 == 0
        ):
            self.total_nodes_expanded += 1
            self.total_planning_time_seconds += time.perf_counter() - start_time
            return Action()

        end_tick = min(config.shift_ticks, state.tick + self._horizon)
        ctx = _SearchContext(
            config=config,
            end_tick=end_tick,
            apply_closing=(end_tick == config.shift_ticks),
            use_heuristic=self._use_heuristic,
            demand_model=self._demand_model,
        )

        # Los Boxes ya ocupados al inicio del horizonte aportan un coste de horas extra
        # constante en todas las ramas, por lo que etiquetarlos con Gravedad 1 no altera el óptimo.
        initial_state = _SearchState(
            tick=state.tick,
            operating_room_remaining=tuple(sorted(state.operating_room_remaining)),
            box_remaining=tuple(sorted(_BoxSlot(rem, 1) for rem in state.box_remaining)),
            waiting_3=state.waiting_severity_3,
            waiting_2=state.waiting_severity_2,
            waiting_1=state.waiting_severity_1,
        )

        outcome = _run_best_first_search(initial_state, ctx)

        chosen_action = Action()
        cursor = outcome.goal_state
        while cursor in outcome.parent_map:
            prev_state, action = outcome.parent_map[cursor]
            if prev_state == initial_state:
                chosen_action = action
                break
            cursor = prev_state

        self.total_nodes_expanded += outcome.nodes_expanded
        self.total_planning_time_seconds += time.perf_counter() - start_time
        return chosen_action


class UCSPlanner(_RecedingHorizonSearchPlanner):
    """Política de búsqueda no informada (UCS, `h=0`) por horizonte deslizante."""

    def __init__(
        self,
        horizon: int = 4,
        nominal_durations: Mapping[Severity, int] | None = None,
    ) -> None:
        super().__init__(
            use_heuristic=False,
            horizon=horizon,
            nominal_durations=nominal_durations,
        )


class AStarPlanner(_RecedingHorizonSearchPlanner):
    """Política de búsqueda informada (A* con heurística admisible) por horizonte deslizante."""

    def __init__(
        self,
        horizon: int = 4,
        nominal_durations: Mapping[Severity, int] | None = None,
    ) -> None:
        super().__init__(
            use_heuristic=True,
            horizon=horizon,
            nominal_durations=nominal_durations,
        )
