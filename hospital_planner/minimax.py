"""Planificador Minimax con poda Alfa-Beta bajo optimización robusta.

Alterna nodos de decisión Max (admitir Pacientes o reservar Buffer) y nodos
adversariales Min que eligen el peor evento discreto disponible (llegada
imprevista de Gravedad 3 o prolongación de atención en curso) respetando un
presupuesto máximo de eventos adversos (`adversary_budget`) dentro del
horizonte. Incorpora ordenación básica de movimientos y poda Alfa-Beta
activable/desactivable con conteo de nodos evaluados y podas realizadas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time

from hospital_planner._canonical import (
    BoxSlot,
    CanonicalState,
    advance_rooms,
    generate_valid_actions,
    leaf_heuristic_cost,
    validate_nominal_durations,
)
from hospital_planner.cost import buffer_step_cost, closing_penalty, waiting_step_cost
from hospital_planner.models import (
    Action,
    HospitalConfig,
    HospitalState,
    Severity,
)


@dataclass
class _MinimaxContext:
    """Contexto mutable de evaluación y métricas para una decisión Minimax."""

    config: HospitalConfig
    nodes_evaluated: int = 0
    alpha_beta_prunes: int = 0


@dataclass(frozen=True)
class _PreparedAction:
    """Acción válida con su estado posterior y coste inmediato precalculados."""

    action: Action
    post_state: CanonicalState
    immediate_cost: float


class MinimaxPlanner:
    """Planificador Minimax por horizonte deslizante con poda Alfa-Beta."""

    def __init__(
        self,
        depth: int = 2,
        adversary_budget: int = 1,
        use_alpha_beta: bool = True,
        nominal_durations: Mapping[Severity, int] | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError(f"`depth` debe ser >= 1; recibido {depth}")
        if adversary_budget < 0:
            raise ValueError(
                f"`adversary_budget` debe ser >= 0; recibido {adversary_budget}"
            )

        self._depth = depth
        self._adversary_budget = adversary_budget
        self._use_alpha_beta = use_alpha_beta
        self._nominal_durations = validate_nominal_durations(nominal_durations)

        self.total_nodes_evaluated: int = 0
        self.total_alpha_beta_prunes: int = 0
        self.total_planning_time_seconds: float = 0.0
        self.decisions_made: int = 0
        self.last_nodes_evaluated: int = 0
        self.last_alpha_beta_prunes: int = 0
        self.last_decision_time_seconds: float = 0.0
        self.last_root_utility: float = 0.0

    @property
    def name(self) -> str:
        """Nombre identificativo de la política."""
        return "minimax"

    @property
    def depth(self) -> int:
        """Profundidad máxima en niveles Max-Min."""
        return self._depth

    @property
    def adversary_budget(self) -> int:
        """Presupuesto máximo de eventos adversos dentro del horizonte."""
        return self._adversary_budget

    @property
    def use_alpha_beta(self) -> bool:
        """Indica si la poda Alfa-Beta está activada."""
        return self._use_alpha_beta

    def choose_action(
        self, state: HospitalState, config: HospitalConfig
    ) -> Action:
        """Selecciona la acción que maximiza la utilidad garantizada frente al peor caso."""
        start_time = time.perf_counter()
        self.decisions_made += 1

        if (
            state.waiting_severity_3 == 0
            and state.waiting_severity_2 == 0
            and state.waiting_severity_1 == 0
        ):
            elapsed = time.perf_counter() - start_time
            self.last_nodes_evaluated = 1
            self.last_alpha_beta_prunes = 0
            self.last_decision_time_seconds = elapsed
            self.last_root_utility = 0.0
            self.total_nodes_evaluated += 1
            self.total_planning_time_seconds += elapsed
            return Action()

        root = CanonicalState(
            tick=state.tick,
            operating_room_remaining=tuple(sorted(state.operating_room_remaining)),
            box_remaining=tuple(sorted(BoxSlot(rem, 1) for rem in state.box_remaining)),
            waiting_3=state.waiting_severity_3,
            waiting_2=state.waiting_severity_2,
            waiting_1=state.waiting_severity_1,
        )

        ctx = _MinimaxContext(config=config)
        ctx.nodes_evaluated += 1  # Nodo Max raíz

        ordered_actions = self._prepare_ordered_actions(root, config)
        best_action = ordered_actions[0].action
        best_utility = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for prepared in ordered_actions:
            child_alpha = alpha + prepared.immediate_cost
            child_beta = beta + prepared.immediate_cost
            future_utility = self._min_value(
                post_state=prepared.post_state,
                remaining_depth=self._depth - 1,
                remaining_budget=self._adversary_budget,
                alpha=child_alpha,
                beta=child_beta,
                ctx=ctx,
            )
            utility = -prepared.immediate_cost + future_utility
            if utility > best_utility:
                best_utility = utility
                best_action = prepared.action
            if self._use_alpha_beta and best_utility > alpha:
                alpha = best_utility

        elapsed = time.perf_counter() - start_time
        self.last_nodes_evaluated = ctx.nodes_evaluated
        self.last_alpha_beta_prunes = ctx.alpha_beta_prunes
        self.last_decision_time_seconds = elapsed
        self.last_root_utility = best_utility
        self.total_nodes_evaluated += ctx.nodes_evaluated
        self.total_alpha_beta_prunes += ctx.alpha_beta_prunes
        self.total_planning_time_seconds += elapsed
        return best_action

    def _prepare_ordered_actions(
        self,
        state: CanonicalState,
        config: HospitalConfig,
    ) -> list[_PreparedAction]:
        """Genera y ordena las acciones factibles por menor coste inmediato y mayor Gravedad."""
        prepared: list[_PreparedAction] = []
        for action in generate_valid_actions(state, config):
            post_or = list(state.operating_room_remaining)
            if action.admit_severity_3 > 0:
                post_or.extend([self._nominal_durations[3]] * action.admit_severity_3)

            post_box = list(state.box_remaining)
            if action.admit_severity_2 > 0:
                post_box.extend(
                    [BoxSlot(self._nominal_durations[2], 2)] * action.admit_severity_2
                )
            if action.admit_severity_1 > 0:
                post_box.extend(
                    [BoxSlot(self._nominal_durations[1], 1)] * action.admit_severity_1
                )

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
            immediate_cost = step_wait_cost + buf_eval.total_cost

            post_state = CanonicalState(
                tick=state.tick + 1,
                operating_room_remaining=tuple(post_or),
                box_remaining=tuple(post_box),
                waiting_3=post_w3,
                waiting_2=post_w2,
                waiting_1=post_w1,
            )
            prepared.append(
                _PreparedAction(
                    action=action,
                    post_state=post_state,
                    immediate_cost=immediate_cost,
                )
            )

        # Ordenación heurística: menor coste inmediato primero; a igualdad, mayor Gravedad admitida
        prepared.sort(
            key=lambda item: (
                item.immediate_cost,
                -item.action.admit_severity_3,
                -item.action.admit_severity_2,
                -item.action.admit_severity_1,
            )
        )
        return prepared

    def _max_value(
        self,
        state: CanonicalState,
        remaining_depth: int,
        remaining_budget: int,
        alpha: float,
        beta: float,
        ctx: _MinimaxContext,
    ) -> float:
        """Evalúa un nodo Max devolviendo la máxima utilidad garantizada (-coste)."""
        ctx.nodes_evaluated += 1

        if state.tick >= ctx.config.shift_ticks or remaining_depth == 0:
            return -leaf_heuristic_cost(state, ctx.config, self._nominal_durations)

        ordered_actions = self._prepare_ordered_actions(state, ctx.config)
        best_max = float("-inf")
        last_idx = len(ordered_actions) - 1

        for idx, prepared in enumerate(ordered_actions):
            child_alpha = alpha + prepared.immediate_cost
            child_beta = beta + prepared.immediate_cost
            future_utility = self._min_value(
                post_state=prepared.post_state,
                remaining_depth=remaining_depth - 1,
                remaining_budget=remaining_budget,
                alpha=child_alpha,
                beta=child_beta,
                ctx=ctx,
            )
            utility = -prepared.immediate_cost + future_utility
            if utility > best_max:
                best_max = utility
            if self._use_alpha_beta:
                if best_max >= beta:
                    if idx < last_idx:
                        ctx.alpha_beta_prunes += 1
                    break
                if best_max > alpha:
                    alpha = best_max

        return best_max

    def _min_value(
        self,
        post_state: CanonicalState,
        remaining_depth: int,
        remaining_budget: int,
        alpha: float,
        beta: float,
        ctx: _MinimaxContext,
    ) -> float:
        """Evalúa un nodo adversarial Min eligiendo el peor evento discreto factible."""
        ctx.nodes_evaluated += 1
        config = ctx.config
        post_or = post_state.operating_room_remaining
        post_box = post_state.box_remaining
        has_active_rooms = bool(post_or or post_box)
        is_shift_end = post_state.tick >= config.shift_ticks

        # Eventos discretos ordenados de peor a mejor para maximizar podas Alfa-Beta:
        # (progress, arrival_severity_3, budget_cost)
        events: list[tuple[int, int, int]] = []
        if is_shift_end:
            if remaining_budget > 0 and has_active_rooms:
                events.append((0, 0, 1))  # Prolongación en el cierre (horas extra)
            events.append((1, 0, 0))  # Evolución nominal
        else:
            if remaining_budget > 0:
                events.append((1, 1, 1))  # Llegada imprevista de Gravedad 3
                if has_active_rooms:
                    events.append((0, 0, 1))  # Prolongación de atención en curso
            events.append((1, 0, 0))  # Evolución nominal

        best_min = float("inf")
        last_idx = len(events) - 1

        for idx, (progress, arr_3, budget_cost) in enumerate(events):
            next_or, next_box = advance_rooms(post_or, post_box, progress)

            if is_shift_end:
                unattended: dict[Severity, int] = {
                    3: post_state.waiting_3,
                    2: post_state.waiting_2,
                    1: post_state.waiting_1,
                }
                overtime: dict[Severity, int] = {
                    3: len(next_or),
                    2: sum(1 for slot in next_box if slot.severity == 2),
                    1: sum(1 for slot in next_box if slot.severity == 1),
                }
                unatt_cost, over_cost = closing_penalty(
                    unattended_by_severity=unattended,
                    overtime_by_severity=overtime,
                    weights=config.cost_weights,
                )
                value = -(unatt_cost + over_cost)
            else:
                next_state = CanonicalState(
                    tick=post_state.tick,
                    operating_room_remaining=next_or,
                    box_remaining=next_box,
                    waiting_3=post_state.waiting_3 + arr_3,
                    waiting_2=post_state.waiting_2,
                    waiting_1=post_state.waiting_1,
                )
                value = self._max_value(
                    state=next_state,
                    remaining_depth=remaining_depth,
                    remaining_budget=remaining_budget - budget_cost,
                    alpha=alpha,
                    beta=beta,
                    ctx=ctx,
                )

            if value < best_min:
                best_min = value
            if self._use_alpha_beta:
                if best_min <= alpha:
                    if idx < last_idx:
                        ctx.alpha_beta_prunes += 1
                    break
                if best_min < beta:
                    beta = best_min

        return best_min
