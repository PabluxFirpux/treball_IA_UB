# 05: Planificador Minimax con poda Alfa-Beta (optimización robusta)

**What to build:** Planificador **Minimax** por horizonte deslizante bajo formulación de optimización robusta, donde el nodo adversarial Min elige el peor evento discreto (prolongación de atención crítica o llegada imprevista de **Gravedad** 3) acotado por un presupuesto máximo de eventos adversos (`adversary_budget`). Incorpora poda Alfa-Beta con ordenación de movimientos, conteo de nodos evaluados y podados, integración en `run_simulation` y CLI `simulate`, y tests de equivalencia exacta y eficiencia de poda.

**Blocked by:** 01 (Tracer bullet — Simulador de Jornada con política Greedy y CLI básica)

**Status:** ready-for-agent

- [ ] El planificador **Minimax** modela un adversario Min sobre el mismo conjunto de eventos de incertidumbre (retrasos y llegadas de **Gravedad** 3) limitado por un presupuesto configurable `adversary_budget` dentro del horizonte.
- [ ] Implementa poda Alfa-Beta activable/desactivable, ordenación básica de acciones y registro de nodos evaluados y podas Alfa-Beta realizadas.
- [ ] La política `minimax` está integrada en `run_simulation` y es seleccionable desde la CLI `simulate` con parámetros de profundidad y presupuesto adversarial.
- [ ] Los tests verifican que **Minimax con poda Alfa-Beta** devuelve exactamente la misma decisión/utilidad que Minimax sin poda evaluando menos o igual número de nodos, que cumple todos los invariantes físicos y que protege el **Buffer** frente al peor caso.
