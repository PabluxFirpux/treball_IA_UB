# 03: Búsqueda determinista — UCS y A* (offline y horizonte deslizante) con heurística admisible

**What to build:** Implementación de búsqueda no informada (**UCS**, `h=0`) e informada (**A\***) sobre representación canónica de estados (con poda de estados simétricos/dominados) y heurística admisible `h(n)` de cota inferior de espera inevitable. Incluye la costura `plan_offline` para validación determinista óptima, la integración de `ucs` y `astar` en modo horizonte deslizante dentro de `run_simulation` y la CLI `simulate`, y tests de optimalidad, admisibilidad y reducción de nodos expandidos.

**Blocked by:** 01 (Tracer bullet — Simulador de Jornada con política Greedy y CLI básica)

**Status:** ready-for-agent

- [ ] La búsqueda utiliza una representación canónica de **Quirófanos** y **Boxes** ocupados que evita explorar permutaciones simétricas de salas idénticas.
- [ ] La costura `plan_offline(scenario, config, use_heuristic=True|False)` ejecuta **A\*** y **UCS** registrando coste óptimo, secuencia de decisiones, nodos expandidos y tiempo de cómputo.
- [ ] Las políticas `ucs` y `astar` (con horizonte configurable) funcionan a través de `run_simulation` y son seleccionables desde la CLI `simulate`.
- [ ] Los tests en `plan_offline` verifican que **A\*** y **UCS** obtienen exactamente el mismo coste óptimo en escenarios deterministas, que `h(n)` nunca sobreestima el coste óptimo restante (admisibilidad) y que **A\*** expande menor o igual número de nodos que **UCS**.
- [ ] Los tests en `run_simulation` verifican que `astar` respeta todos los invariantes de **Quirófanos**, **Boxes**, **Doctores** y no-expulsión.
