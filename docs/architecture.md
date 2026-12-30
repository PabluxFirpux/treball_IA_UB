# Arquitectura del Sistema y Diagramas UML

Este documento describe la arquitectura del paquete `hospital_planner`, sus módulos, el modelo de clases y el flujo computacional que integra **Greedy**, **UCS**, **A\***, **Expectimax** y **Minimax con poda Alfa-Beta**. Está redactado para incorporarse directamente en la memoria final del proyecto y mantiene estricta coherencia con [`GLOSSARY.md`](../GLOSSARY.md) y [`docs/adr/0001-triage-and-receding-horizon-model.md`](adr/0001-triage-and-receding-horizon-model.md).

---

## 1. Visión general y separación de responsabilidades

La arquitectura separa el **mundo real simulado** (que conoce la duración real `actual_duration` de cada **Paciente** y ejecuta las transiciones no expulsivas) de los **planificadores de IA** (que únicamente observan el estado canónico `HospitalState` con tiempos restantes nominales y colas por **Gravedad**).

| Capa / Módulo | Responsabilidad principal |
| :--- | :--- |
| `models.py` | Estructuras inmutables del dominio (`HospitalConfig`, `BufferTarget`, `CostWeights`, `Patient`, `Scenario`, `HospitalState`, `Action`, `SimulationResult`, `CostBreakdown`). |
| `cost.py` | Función de coste compartida (`waiting_step_cost`, `buffer_step_cost`, `closing_penalty`) empleada idénticamente por el simulador y todos los algoritmos. |
| `scenarios.py` | Generador sintético reproducible (`generate_scenario`) con perfiles `normal`, `alta_saturacion` y `oleada_urgencias`, e I/O sin pérdida en JSON y CSV (`save_scenario`, `load_scenario`). |
| `simulator.py` | Motor discreto no expulsivo de la **Jornada** (`run_simulation`), validación estricta de capacidades de **Quirófanos**, **Boxes** y **Doctores**, y registro de historial para métricas y Gantt. |
| `_canonical.py` | Primitivas canónicas compartidas (`CanonicalState`, `BoxSlot`, generación de acciones factibles, avance de **Quirófanos** y **Boxes**, coste de paso y heurística de nodo hoja). |
| `planner.py` | Interfaz común `Planner` (`Protocol`) y política de referencia `GreedyPlanner`. |
| `search.py` | Búsqueda determinista óptima `plan_offline` (UCS y A\* con heurística admisible FIFO) y planificadores por horizonte deslizante `UCSPlanner` y `AStarPlanner`. |
| `expectimax.py` | `ExpectimaxPlanner` y `DurationVariationProbs`: árbol Max–Chance con variación de duración (20%/60%/20%) y llegadas imprevistas de **Gravedad** 2 y 3. |
| `minimax.py` | `MinimaxPlanner`: árbol Max–Min con presupuesto de eventos adversos (`adversary_budget`), ordenación de acciones y poda Alfa-Beta activable/desactivable. |
| `benchmark.py` y `charts.py` | Runner comparativo multi-perfil y multi-semilla (`run_benchmark`), agregación con `numpy`, exportación CSV/JSON y renderizado headless en `matplotlib` (comparativas y diagramas de Gantt). |
| `cli.py` y `__main__.py` | Interfaz de línea de comandos con los subcomandos `generate`, `simulate` y `benchmark`. |

---

## 2. Diagrama UML de clases

El siguiente diagrama de clases en Mermaid recoge las entidades principales del dominio, la jerarquía común de planificadores y los componentes de búsqueda *offline* y *benchmarking*.

```mermaid
classDiagram
    direction TB

    class HospitalConfig {
        +int operating_rooms
        +int boxes
        +int doctors
        +int doctors_per_operating_room
        +int doctors_per_box
        +int shift_ticks
        +int tick_minutes
        +BufferTarget buffer_target
        +CostWeights cost_weights
    }

    class BufferTarget {
        +int min_free_operating_rooms
        +int min_free_boxes
    }

    class CostWeights {
        +float wait_severity_3
        +float wait_severity_2
        +float wait_severity_1
        +float buffer_operating_room_penalty
        +float buffer_box_penalty
        +float closing_severity_3
        +float closing_severity_2
        +float closing_severity_1
        +wait_weight(severity) float
        +closing_weight(severity) float
    }

    class Patient {
        +str patient_id
        +int arrival_tick
        +Severity severity
        +int nominal_duration
        +Optional~int~ actual_duration
        +int effective_actual_duration
    }

    class Scenario {
        +str name
        +HospitalConfig config
        +tuple~Patient~ patients
        +Optional~ScenarioProfile~ profile
        +Optional~int~ seed
    }

    class HospitalState {
        +int tick
        +tuple~int~ operating_room_remaining
        +tuple~int~ box_remaining
        +int waiting_severity_3
        +int waiting_severity_2
        +int waiting_severity_1
        +free_operating_rooms(config) int
        +free_boxes(config) int
        +free_doctors(config) int
        +canonical_key() tuple
    }

    class Action {
        +int admit_severity_3
        +int admit_severity_2
        +int admit_severity_1
    }

    class SimulationResult {
        +str policy_name
        +HospitalConfig config
        +tuple~AssignmentRecord~ assignments
        +tuple~str~ unattended_patient_ids
        +tuple~str~ overtime_patient_ids
        +tuple~TickSnapshot~ snapshots
        +CostBreakdown cost_breakdown
        +float total_cost
    }

    class CostBreakdown {
        +float total_waiting_cost
        +float total_buffer_cost
        +float total_closing_cost
        +float total_cost
    }

    class Planner {
        <<interface>>
        +str name
        +choose_action(state, config) Action
    }

    class GreedyPlanner {
        +str name
        +choose_action(state, config) Action
    }

    class UCSPlanner {
        +int horizon
        +int total_nodes_expanded
        +choose_action(state, config) Action
    }

    class AStarPlanner {
        +int horizon
        +int total_nodes_expanded
        +choose_action(state, config) Action
    }

    class DurationVariationProbs {
        +float short
        +float nominal
        +float prolonged
    }

    class ExpectimaxPlanner {
        +int depth
        +DurationVariationProbs duration_probs
        +float arrival_prob_severity_3
        +float arrival_prob_severity_2
        +int total_nodes_evaluated
        +choose_action(state, config) Action
    }

    class MinimaxPlanner {
        +int depth
        +int adversary_budget
        +bool use_alpha_beta
        +int total_nodes_evaluated
        +int total_alpha_beta_prunes
        +choose_action(state, config) Action
    }

    class CanonicalState {
        +int tick
        +tuple~int~ operating_room_remaining
        +tuple~BoxSlot~ box_remaining
        +int waiting_3
        +int waiting_2
        +int waiting_1
    }

    class OfflinePlanResult {
        +SearchAlgorithm algorithm
        +float total_cost
        +tuple~Action~ actions
        +int nodes_expanded
        +int nodes_generated
        +tuple~PathEstimate~ path_estimates
    }

    class BenchmarkReport {
        +HospitalConfig config
        +tuple~str~ profiles
        +tuple~PolicyName~ policies
        +tuple~BenchmarkRunMetrics~ runs
        +tuple~AggregatedPolicyMetrics~ aggregated
    }

    HospitalConfig *-- BufferTarget
    HospitalConfig *-- CostWeights
    Scenario *-- HospitalConfig
    Scenario "1" o-- "*" Patient
    SimulationResult *-- CostBreakdown
    SimulationResult --> HospitalConfig

    Planner <|.. GreedyPlanner
    Planner <|.. UCSPlanner
    Planner <|.. AStarPlanner
    Planner <|.. ExpectimaxPlanner
    Planner <|.. MinimaxPlanner

    ExpectimaxPlanner *-- DurationVariationProbs
    UCSPlanner ..> CanonicalState : usa
    AStarPlanner ..> CanonicalState : usa
    ExpectimaxPlanner ..> CanonicalState : usa
    MinimaxPlanner ..> CanonicalState : usa
    Planner ..> HospitalState : observa
    Planner ..> Action : devuelve
    BenchmarkReport ..> SimulationResult : agrega
    OfflinePlanResult ..> Action : secuencia óptima
```

---

## 3. Diagrama UML de flujo computacional

El flujo computacional muestra cómo el motor discreto `run_simulation` avanza tick a tick a lo largo de la **Jornada**, delegando la decisión en la política seleccionada (o cómo `plan_offline` resuelve el problema determinista completo en un único paso previo) y generando al final las tablas y visualizaciones de evaluación.

```mermaid
flowchart TD
    Start(["Inicio de Jornada (tick = 0)"]) --> Input["Cargar Scenario (JSON/CSV o generador sintético)"]
    Input --> Mode{"¿Modo de ejecución?"}

    Mode -- "Determinista offline" --> Offline["plan_offline(): UCS (h=0) o A* (h admisible)"]
    Offline --> OfflineOut["OfflinePlanResult (coste óptimo, acciones, nodos)"]

    Mode -- "Simulación online (horizonte deslizante)" --> TickLoop{"¿tick < shift_ticks?"}

    TickLoop -- "Sí" --> Arrivals["1. Incorporar Pacientes con arrival_tick == tick a colas por Gravedad (3, 2, 1)"]
    Arrivals --> BuildState["2. Construir HospitalState canónico (tiempos nominales ordenados, sin actual_duration)"]
    BuildState --> Dispatch{"Política planificadora"}

    Dispatch -- "Greedy" --> PolGreedy["Admitir inmediatamente 3 > 2 > 1 hasta agotar Quirófanos, Boxes o Doctores (sin Buffer)"]
    Dispatch -- "UCS / A*" --> PolSearch["Búsqueda best-first en [tick, tick + H] con estado canónico y f(n) = g(n) + h(n)"]
    Dispatch -- "Expectimax" --> PolExp["Árbol Max-Chance (profundidad d): variación duración 20/60/20 + llegadas G2/G3 + heurística hoja"]
    Dispatch -- "Minimax α-β" --> PolMin["Árbol Max-Min (profundidad d, presupuesto B): peor evento (G3 o retraso) + poda Alfa-Beta"]

    PolGreedy --> Validate
    PolSearch --> Validate
    PolExp --> Validate
    PolMin --> Validate

    Validate["3. Validar Action contra colas y capacidad física (Quirófanos, Boxes, Doctores)"] --> Admit["4. Admisión no expulsiva: G3 -> Quirófano, G2/G1 -> Box"]
    Admit --> StepCost["5. Contabilizar coste de espera (50/10/1) y violaciones blandas de Buffer (+8/+3)"]
    StepCost --> Advance["6. Avanzar reloj 1 tick usando actual_duration y liberar recursos finalizados"]
    Advance --> NextTick["tick = tick + 1"]
    NextTick --> TickLoop

    TickLoop -- "No (Fin de Jornada)" --> Closing["7. Penalización de cierre (no atendidos y horas extra: 100/30/5)"]
    Closing --> Result["Construir SimulationResult y CostBreakdown"]
    Result --> Export["Benchmark / CLI: exportar runs.csv, summary.csv, JSON, gráficas PNG y diagramas de Gantt"]
    Export --> Fin(["Fin"])
```

---

## 4. Resumen comparativo de los algoritmos integrados

| Política | Modelo del entorno | Optimización | Reserva de **Buffer** | Métricas de eficiencia registradas |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy** | Miope (tick actual) | Admisión inmediata `3 > 2 > 1` | Ninguna (ocupa todo recurso libre) | Tiempo de cómputo |
| **UCS** | Determinista (`h = 0`) | Coste mínimo exacto (offline u horizonte `H`) | Solo por penalización blanda de **Buffer** | Nodos expandidos, tiempo |
| **A\*** | Determinista (`h` admisible FIFO) | Mismo coste óptimo que UCS con menos nodos | Solo por penalización blanda de **Buffer** | Nodos expandidos, tiempo, `h(n)` |
| **Expectimax** | Estocástico (nodos Chance) | Máxima utilidad esperada (`-E[coste]`) | Emergente ante riesgo esperado de llegadas G2/G3 y retrasos | Nodos evaluados, tiempo |
| **Minimax (α-β)** | Adversarial acotado (`adversary_budget`) | Máxima utilidad garantizada en el peor caso | Defensiva ante llegada adversa de G3 o prolongación | Nodos evaluados, podas `α-β`, tiempo |

---

## 5. Decisiones clave de diseño (referencia ADR-0001)

1. **Estado canónico sin simetrías**: los tiempos restantes de **Quirófanos** y **Boxes** ocupados se almacenan como tuplas ordenadas (`CanonicalState`), colapsando permutaciones equivalentes de **Quirófanos** o **Boxes** idénticos y reduciendo drásticamente el factor de ramificación en **UCS**, **A\***, **Expectimax** y **Minimax**.
2. **Separación entre conocimiento del planificador y realidad**: `HospitalState` nunca expone `actual_duration`. Si una atención se prolonga más allá de `nominal_duration`, el planificador únicamente observa que el recurso continúa ocupado (`nominal_remaining >= 1`).
3. **Justificación del modelo simplificado**: tal como recoge [`ADR-0001`](adr/0001-triage-and-receding-horizon-model.md), la eliminación de especialidades quirúrgicas y la sustitución de la OR-Library por el generador sintético parametrizable permiten aislar y demostrar empíricamente el fenómeno central de la asignatura: cómo cada algoritmo de IA gestiona la reserva preventiva de **Buffer** bajo incertidumbre.
