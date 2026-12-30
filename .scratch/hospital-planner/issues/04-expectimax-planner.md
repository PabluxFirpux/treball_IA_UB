# 04: Planificador Expectimax (incertidumbre en duraciones y llegadas urgentes)

**What to build:** Planificador **Expectimax** por horizonte deslizante que alterna nodos de decisión Max (admitir **Pacientes** en cola o reservar **Buffer**) y nodos de azar Chance (distribución discretizada de duración corta/nominal/prolongada + llegadas imprevistas de **Gravedad** 2 y 3), con límite de profundidad configurable, evaluación heurística en nodos hoja, integración en `run_simulation` y CLI `simulate`, y tests verificando reserva emergente de **Buffer**.

**Blocked by:** 01 (Tracer bullet — Simulador de Jornada con política Greedy y CLI básica)

**Status:** ready-for-agent

- [ ] El planificador **Expectimax** modela explícitamente nodos Max y nodos Chance con probabilidades configurables de variación de duración (por defecto 20% corta / 60% nominal / 20% prolongada) y llegadas urgentes de **Gravedad** 2 y 3.
- [ ] Soporta profundidad máxima configurable con evaluación heurística en hojas y registra nodos evaluados y tiempo de decisión.
- [ ] La política `expectimax` está integrada en `run_simulation` y es seleccionable desde la CLI `simulate` con parámetros de profundidad/probabilidades.
- [ ] Los tests verifican que cumple todos los invariantes de recursos y que, en escenarios diseñados con llegadas imprevistas de **Gravedad** 3 o 2 tras **Pacientes** de **Gravedad** 1, **Expectimax** reserva **Buffer** de forma emergente logrando menor coste total que **Greedy**.
