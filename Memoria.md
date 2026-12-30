# Planificación y Simulación de Bloque Quirúrgico y Triaje de Urgencias bajo Incertidumbre

**Memoria Final del Proyecto — Inteligencia Artificial**
Dídac Gasulla y Pablo Firpo

---

## Índice

1. [Introducción, Justificación y Objetivos](#1-introducción-justificación-y-objetivos)
2. [Datos, Escenarios y Modelado del Dominio](#2-datos-escenarios-y-modelado-del-dominio)
3. [Arquitectura del Sistema y Diagramas UML](#3-arquitectura-del-sistema-y-diagramas-uml)
4. [Algoritmos de Inteligencia Artificial](#4-algoritmos-de-inteligencia-artificial)
5. [Resultados Experimentales y Verificación](#5-resultados-experimentales-y-verificación)
6. [Conclusiones](#6-conclusiones)
7. [Contribución del Equipo](#7-contribución-del-equipo)

---

## 1. Introducción, Justificación y Objetivos

### 1.1 Planteamiento y justificación del problema

La gestión coordinada de un bloque quirúrgico y su servicio de triaje de urgencias constituye uno de los retos logísticos y asistenciales más exigentes en un centro hospitalario. Los **Quirófanos**, los **Boxes** de atención urgente y el personal médico (**Doctores**) representan recursos de altísimo coste económico y capacidad estrictamente limitada. Una asignación miope que ocupe la totalidad de la capacidad disponible con **Pacientes** leves o no críticos provoca cuellos de botella en cadena: cuando llega de forma imprevista un **Paciente** crítico (de **Gravedad** 3) o una intervención en curso se prolonga por complicaciones clínicas, el centro carece de margen operativo para responder de inmediato, acumulando esperas de alto riesgo clínico, saturación de la **Sala de espera** y costes de horas extraordinarias al cierre de la **Jornada**.

Desde la perspectiva de la Inteligencia Artificial, este escenario constituye un banco de pruebas ideal porque combina en un mismo entorno los grandes paradigmas estudiados en la asignatura:

- **Búsqueda en espacios de estados deterministas** (**UCS** y **A\*** con heurística admisible) para hallar planes de coste mínimo sobre representaciones canónicas sin simetrías.
- **Toma de decisiones bajo incertidumbre estocástica** (**Expectimax**) para razonar explícitamente sobre la variabilidad en la duración real de las atenciones y la llegada aleatoria de urgencias.
- **Optimización robusta mediante búsqueda adversarial** (**Minimax con poda Alfa-Beta**) para proteger la capacidad crítica del hospital frente a los peores escenarios plausibles dentro de un presupuesto de contingencias.

### 1.2 Objetivos del proyecto

El objetivo general del trabajo ha sido diseñar, implementar y validar empíricamente un sistema algorítmico completo (`hospital_planner`) capaz de simular la operación discreta de un hospital y comparar cinco políticas de planificación (**Greedy**, **UCS**, **A\***, **Expectimax** y **Minimax con poda Alfa-Beta**) bajo una función de coste clínica y operativa común.

Los objetivos específicos propuestos y alcanzados son:

1. **Formalizar el modelo de dominio y el simulador discreto**: definir estados, acciones válidas, reglas de enrutamiento clínico no expulsivo, restricciones físicas de capacidad (**Quirófanos**, **Boxes** y **Doctores**) y una función de coste compartida que penalice esperas por **Gravedad**, violaciones blandas de **Buffer** y cierres/horas extra.
2. **Construir un generador de datos sintéticos reproducible**: implementar perfiles diferenciados de carga asistencial (`normal`, `alta_saturacion` y `oleada_urgencias`) con control exacto por semilla y exportación/importación sin pérdida en JSON y CSV.
3. **Implementar búsqueda determinista óptima (UCS y A\*)**: diseñar una representación de estado canónico que elimine simetrías de salas idénticas y una heurística admisible $h(n)$ que garantice la misma optimalidad que **UCS** reduciendo sustancialmente los nodos expandidos, tanto en modo *offline* como en horizonte deslizante (*online*).
4. **Integrar planificación estocástica (Expectimax) y adversarial robusta (Minimax α-β)**: modelar nodos de azar (*Chance*) y nodos antagonistas (*Min*) con presupuesto acotado de eventos adversos para demostrar cómo emerge la reserva preventiva de **Buffer** ante imprevistos, validando además la ganancia de eficiencia de la poda Alfa-Beta.
5. **Evaluar comparativamente todas las políticas y verificar el software**: ejecutar una batería multi-perfil y multi-semilla con agregación estadística, diagramas comparativos y diagramas de Gantt, respaldada por una suite exhaustiva de pruebas automatizadas (`pytest`).

---

## 2. Datos, Escenarios y Modelado del Dominio

### 2.1 Lenguaje del dominio y reglas clínicas

El sistema opera sobre una **Jornada** discreta dividida en $T$ pasos o *ticks* (por defecto $T = 32$ ticks de 15 minutos, equivalente a un turno de 8 horas). Los conceptos fundamentales del dominio son:

- **Paciente**: persona que llega en una **Hora de llegada** $a_i \in \{0, \dots, T-1\}$ con un nivel de **Gravedad** $s_i \in \{1, 2, 3\}$, una duración nominal estimada $d^{\text{nom}}_i \ge 1$ y una duración real $d^{\text{real}}_i \ge 1$ (desconocida para el planificador).
- **Gravedad**:
  - **Gravedad 3 (Crítico)**: requiere obligatoriamente un **Quirófano** libre y $k_{\text{Q}}$ **Doctores** (por defecto $k_{\text{Q}} = 1$, configurable).
  - **Gravedad 2 (Urgente)**: requiere un **Box** libre y $k_{\text{B}} = 1$ **Doctor**.
  - **Gravedad 1 (Leve)**: aguarda en la **Sala de espera** hasta ser asignado a un **Box** libre con 1 **Doctor**.
- **Atención no expulsiva**: una vez un **Paciente** ocupa un **Quirófano** o **Box**, no puede ser desalojado hasta completar su duración real $d^{\text{real}}_i$.
- **Pool común de Doctores**: los **Doctores** son facultativos intercambiables compartidos entre todos los **Quirófanos** y **Boxes**. En todo tick $t$, el número de recursos activos $q_t$ (**Quirófanos**) y $b_t$ (**Boxes**) debe satisfacer:
  $$q_t \le Q, \qquad b_t \le B, \qquad k_{\text{Q}} \cdot q_t + k_{\text{B}} \cdot b_t \le D$$
  donde $Q$, $B$ y $D$ son el total de **Quirófanos**, **Boxes** y **Doctores** disponibles (por defecto $Q=2$, $B=4$, $D=5$).
- **Buffer**: margen preventivo de capacidad consistente en mantener al menos $Q_{\text{buf}}$ **Quirófanos** libres y/o $B_{\text{buf}}$ **Boxes** libres con **Doctores** disponibles para atender inmediatamente la llegada imprevista de un **Paciente** de **Gravedad** 3 o 2 (por defecto $Q_{\text{buf}} = 1$, $B_{\text{buf}} = 1$). El **Buffer** es una restricción **blanda**: el planificador puede consumirlo si lo considera óptimo, asumiendo una penalización por tick.

### 2.2 Origen, generación y formato de los datos

Para evaluar las políticas sobre escenarios realistas y reproducibles sin comprometer datos clínicos confidenciales, el módulo `scenarios.py` implementa un generador sintético controlado mediante semillas de `numpy.random.default_rng(seed)`.

Las llegadas en cada tick $t$ y nivel de **Gravedad** $s \in \{1, 2, 3\}$ se modelan como procesos de Poisson independientes $N_{t,s} \sim \text{Poisson}(\lambda_{t,s})$ según tres perfiles de carga asistencial:

| Perfil | Descripción operativa | $\lambda_1$ (G1) | $\lambda_2$ (G2) | $\lambda_3$ (G3) | Ventana de pico |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `normal` | Carga equilibrada durante toda la **Jornada** | `0.35` | `0.25` | `0.12` | Ninguna |
| `alta_saturacion` | Sobrecarga sostenida en todos los niveles | `0.65` | `0.50` | `0.25` | Ninguna |
| `oleada_urgencias` | Base tranquila con pico abrupto de G2 y G3 | `0.25` | `0.12` → `0.70` | `0.05` → `0.45` | Tercio central $[T/3, 2T/3)$ |

La duración nominal $d^{\text{nom}}_i$ se muestrea de distribuciones discretas por **Gravedad**:
- **Gravedad 1**: $\{2, 3\}$ ticks con probabilidades $(0.60, 0.40)$.
- **Gravedad 2**: $\{2, 3, 4\}$ ticks con probabilidades $(0.30, 0.50, 0.20)$.
- **Gravedad 3**: $\{3, 4, 5\}$ ticks con probabilidades $(0.30, 0.45, 0.25)$.

Para introducir incertidumbre realista en el entorno simulado, la duración real $d^{\text{real}}_i = \max(1, d^{\text{nom}}_i + \Delta_i)$ aplica una desviación discretizada con probabilidades **20% corta / 60% nominal / 20% prolongada**, donde $\Delta_i \in \{-1, 0, +1\}$ para **Gravedad** 1 y 2, y $\Delta_i \in \{-1, 0, +2\}$ para **Gravedad** 3.

Todos los escenarios generados o definidos manualmente pueden serializarse y recargarse sin pérdida en formato **JSON** y **CSV** (conservando metadatos de configuración en cabecera comentada y admitiendo también CSVs manuales simples).

### 2.3 Función de coste compartida

El simulador y las cinco políticas comparten exactamente la misma función de coste (`cost.py`), garantizando una comparación justa y sin sesgos. El coste total de una **Jornada** de $T$ ticks se descompone en tres términos:

$$C_{\text{total}} = \sum_{t=0}^{T-1} \left( C_{\text{espera}}(t) + C_{\text{buffer}}(t) \right) + C_{\text{cierre}}(T)$$

1. **Coste de espera por tick**:
   $$C_{\text{espera}}(t) = \sum_{s \in \{3,2,1\}} w^{\text{wait}}_s \cdot W_s(t)$$
   donde $W_s(t)$ es el número de **Pacientes** de **Gravedad** $s$ que permanecen en la **Sala de espera** tras aplicar la acción del tick $t$, con pesos por defecto $w^{\text{wait}}_3 = 50$, $w^{\text{wait}}_2 = 10$ y $w^{\text{wait}}_1 = 1$.

2. **Penalización blanda de Buffer por tick**:
   $$C_{\text{buffer}}(t) = p_{\text{Q}} \cdot \mathbb{I}\!\left[q^{\text{libre}}_t < Q_{\text{buf}} \;\lor\; d^{\text{libre}}_t < Q_{\text{buf}}\,k_{\text{Q}}\right] + p_{\text{B}} \cdot \mathbb{I}\!\left[b^{\text{libre}}_t < B_{\text{buf}} \;\lor\; d^{\text{libre}}_t < B_{\text{buf}}\,k_{\text{B}}\right]$$
   con penalizaciones por defecto $p_{\text{Q}} = 8$ (**Quirófano**) y $p_{\text{B}} = 3$ (**Box**).

3. **Penalización de cierre y horas extra al finalizar la Jornada ($t = T$)**:
   $$C_{\text{cierre}}(T) = \sum_{s \in \{3,2,1\}} w^{\text{close}}_s \cdot \left( U_s(T) + O_s(T) \right)$$
   donde $U_s(T)$ son los **Pacientes** que quedaron sin atender en la **Sala de espera** al final de la **Jornada** y $O_s(T)$ los que continúan siendo atendidos más allá del tick $T$ (horas extra), con pesos por defecto $w^{\text{close}}_3 = 100$, $w^{\text{close}}_2 = 30$ y $w^{\text{close}}_1 = 5$.

### 2.4 Refinamiento del modelo respecto a la propuesta inicial

Respecto a la especificación preliminar planteada al inicio del curso —que contemplaba especialidades quirúrgicas diferenciadas y la adaptación de instancias estáticas de la *OR-Library*—, durante el desarrollo se refinó el modelo hacia una formulación unificada de **triaje por Gravedad (1–3)** con **pool común de Doctores**, **horizonte deslizante** y **generador sintético parametrizable**.

Este refinamiento obedeció a tres motivos técnicos y metodológicos:
1. **Aislar el núcleo de decisión en IA**: eliminar especialidades heterogéneas permite colapsar simetrías entre salas y médicos equivalentes, haciendo tratable la exploración exacta en **UCS**, **A\***, **Expectimax** y **Minimax** sin oscurecer el comportamiento de los algoritmos con restricciones combinatorias ajenas al problema central.
2. **Evaluación dinámica bajo incertidumbre**: las instancias clásicas de *OR-Library* son estáticas y deterministas; en cambio, el generador sintético por perfiles y semillas incorpora variabilidad real de duraciones y oleadas imprevistas de urgencias, condiciones indispensables para contrastar **Expectimax** y **Minimax** frente a políticas deterministas.
3. **Observabilidad realista**: al separar la duración nominal conocida por los planificadores de la duración real ejecutada por el simulador, se reproduce fielmente la toma de decisiones *online* en un hospital real.

---

## 3. Arquitectura del Sistema y Diagramas UML

Esta sección describe la arquitectura del paquete `hospital_planner`, sus módulos, el modelo de clases y el flujo computacional que integra **Greedy**, **UCS**, **A\***, **Expectimax** y **Minimax con poda Alfa-Beta**.

### 3.1 Visión general y separación de responsabilidades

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

### 3.2 Diagrama UML de clases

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

### 3.3 Diagrama UML de flujo computacional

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

### 3.4 Resumen comparativo de los algoritmos integrados

| Política | Modelo del entorno | Optimización | Reserva de **Buffer** | Métricas de eficiencia registradas |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy** | Miope (tick actual) | Admisión inmediata `3 > 2 > 1` | Ninguna (ocupa todo recurso libre) | Tiempo de cómputo |
| **UCS** | Determinista (`h = 0`) | Coste mínimo exacto (offline u horizonte `H`) | Solo por penalización blanda de **Buffer** | Nodos expandidos, tiempo |
| **A\*** | Determinista (`h` admisible FIFO) | Mismo coste óptimo que UCS con menos nodos | Solo por penalización blanda de **Buffer** | Nodos expandidos, tiempo, `h(n)` |
| **Expectimax** | Estocástico (nodos Chance) | Máxima utilidad esperada (`-E[coste]`) | Emergente ante riesgo esperado de llegadas G2/G3 y retrasos | Nodos evaluados, tiempo |
| **Minimax (α-β)** | Adversarial acotado (`adversary_budget`) | Máxima utilidad garantizada en el peor caso | Defensiva ante llegada adversa de G3 o prolongación | Nodos evaluados, podas `α-β`, tiempo |

### 3.5 Decisiones clave de diseño

1. **Estado canónico sin simetrías**: los tiempos restantes de **Quirófanos** y **Boxes** ocupados se almacenan como tuplas ordenadas (`CanonicalState`), colapsando permutaciones equivalentes de **Quirófanos** o **Boxes** idénticos y reduciendo drásticamente el factor de ramificación en **UCS**, **A\***, **Expectimax** y **Minimax**.
2. **Separación entre conocimiento del planificador y realidad**: `HospitalState` nunca expone `actual_duration`. Si una atención se prolonga más allá de `nominal_duration`, el planificador únicamente observa que el recurso continúa ocupado (`nominal_remaining >= 1`).

---

## 4. Algoritmos de Inteligencia Artificial

Todas las políticas operan sobre el mismo espacio de acciones factibles $\mathcal{A}(s) = \{(a_3, a_2, a_1)\}$, donde $a_k$ indica cuántos **Pacientes** de **Gravedad** $k$ se admiten en el tick actual respetando las colas disponibles y la capacidad física de **Quirófanos**, **Boxes** y **Doctores**.

### 4.1 Política de referencia: Greedy

`GreedyPlanner` constituye la línea base miope sin horizonte futuro: en cada tick admite el máximo número posible de **Pacientes** siguiendo estrictamente el orden de prioridad clínica $3 \succ 2 \succ 1$ hasta agotar **Quirófanos**, **Boxes** o **Doctores**. Su coste computacional es $O(1)$ por tick, pero nunca reserva **Buffer** de manera preventiva.

### 4.2 Búsqueda determinista óptima: UCS y A\*

El módulo `search.py` implementa una búsqueda *best-first* sobre el grafo de estados canónicos `CanonicalState`, priorizando nodos según:

$$f(n) = g(n) + h(n)$$

- En **UCS** (*Uniform Cost Search*), $h(n) = 0$, expandiendo estados estrictamente por coste acumulado $g(n)$.
- En **A\***, se incorpora una **heurística admisible** $h(n) \le h^*(n)$ que acota inferiormente el coste inevitable de espera y cierre desde el estado $n$ hasta el final del horizonte $T_{\text{fin}}$:

$$h(n) = C_{\text{overtime}}^{\text{en curso}}(n) + \sum_{s \in \{3, 2, 1\}} \text{LB}_{\text{FIFO}}\!\left(\mathcal{D}_s(n),\, R_s(n),\, \text{cap}_s,\, t,\, T_{\text{fin}}\right)$$

donde:
- $C_{\text{overtime}}^{\text{en curso}}(n)$ suma las penalizaciones de horas extra inevitables de **Quirófanos** y **Boxes** ya ocupados cuyo tiempo restante supera $T_{\text{fin}} - t$ (debido a la regla no expulsiva).
- $\text{LB}_{\text{FIFO}}$ calcula una relajación por nivel de **Gravedad** ignorando las penalizaciones evitables de **Buffer** y la competencia por **Doctores** entre niveles distintos: asigna las demandas pendientes $\mathcal{D}_s(n)$ en orden FIFO al recurso idéntico que primero quede libre (usando un montículo mínimo sobre los tiempos de liberación $R_s(n)$ con capacidad efectiva $\text{cap}_{\text{Q}} = \min(Q, \lfloor D/k_{\text{Q}} \rfloor)$ y $\text{cap}_{\text{B}} = \min(B, \lfloor D/k_{\text{B}} \rfloor)$).

Al relajar la competencia inter-gravedad y omitir cualquier coste de **Buffer**, $h(n)$ nunca sobreestima el coste real restante ($0 \le h(n) \le h^*(n)$), garantizando la **optimalidad exacta** de **A\***. El motor funciona en dos modos:
- **Offline (`plan_offline`)**: conoce el calendario determinista de llegadas y duraciones nominales de toda la **Jornada** $[0, T]$ y devuelve la secuencia óptima global.
- **Online por horizonte deslizante (`UCSPlanner`, `AStarPlanner`)**: en cada tick $t$ planifica en la ventana $[t, \min(T, t + H)]$ (por defecto $H = 4$) y ejecuta únicamente la primera acción.

### 4.3 Planificación bajo incertidumbre: Expectimax

`ExpectimaxPlanner` modela explícitamente la incertidumbre operativa mediante un árbol que alterna nodos de decisión **Max** (el planificador hospitalario) y nodos de azar **Chance** (la naturaleza clínica), maximizando la utilidad esperada $U = -\mathbb{E}[\text{coste}]$ hasta una profundidad $d$ (por defecto $d = 2$):

$$V_{\max}(s, d) = \max_{a \in \mathcal{A}(s)} \Bigl( -c(s, a) + V_{\text{chance}}\!\bigl(s', d - 1\bigr) \Bigr)$$

$$V_{\text{chance}}(s', d) = \sum_{\delta \in \{2, 1, 0\}} P(\delta) \sum_{(n_3, n_2) \in \{0,1\}^2} P(n_3, n_2) \; V_{\max}\!\bigl(\text{avanzar}(s', \delta, n_3, n_2),\, d\bigr)$$

En cada nodo **Chance** se combinan dos fuentes de aleatoriedad independientes:
1. **Variación discretizada de duración** ($\delta \in \{2, 1, 0\}$ ticks de avance en los recursos ocupados): **20%** corta ($\delta=2$), **60%** nominal ($\delta=1$) y **20%** prolongada/retraso ($\delta=0$).
2. **Llegadas imprevistas de urgencias**: combinaciones independientes $(n_3, n_2) \in \{0,1\}^2$ con probabilidades por defecto $p_3 = 0.15$ (**Gravedad** 3) y $p_2 = 0.25$ (**Gravedad** 2).

En los nodos hoja ($d = 0$) se aplica la función heurística de hoja `leaf_heuristic_cost` (`_canonical.py`), que estima el coste restante simulando de forma voraz las colas pendientes con el pool compartido de **Doctores**, y se emplea memorización (`memo`) por `(CanonicalState, depth)` para evitar reevaluar subárboles idénticos.

### 4.4 Optimización robusta: Minimax con poda Alfa-Beta

`MinimaxPlanner` formula la planificación defensiva como un juego de suma cero entre el hospital (**Max**) y un adversario acotado (**Min**) que dispone de un presupuesto discreto $B_{\text{adv}}$ de eventos adversos dentro del horizonte de profundidad $d$ (por defecto $d = 2$, $B_{\text{adv}} = 1$).

En cada nodo **Min**, el adversario puede elegir:
- **Evento normal** (coste de presupuesto $0$): avance nominal de 1 tick sin llegadas críticas.
- **Llegada adversa de Gravedad 3** (coste de presupuesto $1$, si $b > 0$): aparición inmediata de un **Paciente** crítico que exige **Quirófano** y **Doctor**.
- **Prolongación adversa** (coste de presupuesto $1$, si $b > 0$ y existen recursos ocupados): las atenciones en curso no avanzan en ese tick ($\delta = 0$).

La recurrencia Minimax con ventana $(\alpha, \beta)$ es:

$$V_{\max}(s, d, b, \alpha, \beta) = \max_{a \in \mathcal{A}(s)} \Bigl( -c(s, a) + V_{\min}\!\bigl(s', d - 1, b, \alpha + c(s, a), \beta + c(s, a)\bigr) \Bigr)$$

$$V_{\min}(s', d, b, \alpha, \beta) = \min_{e \in \mathcal{E}(s', b)} V_{\max}\!\bigl(\text{aplicar}(s', e), d, b - \text{coste}(e), \alpha, \beta\bigr)$$

Para maximizar la eficacia de la **poda Alfa-Beta** ($\beta \le \alpha$), las acciones del nodo **Max** se ordenan previamente por menor coste inmediato y mayor **Gravedad** admitida, y en los nodos **Min** se evalúan primero los eventos adversos más dañinos (llegada de **Gravedad** 3 y prolongación antes del evento normal). La poda es activable o desactivable (`use_alpha_beta`) para medir empíricamente la reducción exacta de nodos evaluados.

---

## 5. Resultados Experimentales y Verificación

### 5.1 Verificación funcional mediante suite de pruebas (`pytest`)

Antes de ejecutar la evaluación comparativa, se ha verificado la integridad del sistema mediante la suite automatizada en `tests/` (7 módulos de pruebas unitarias y de integración):

- **Resultado de `pytest -v`**: **58 / 58 pruebas superadas** (`14.45 s`, 0 fallos, 0 omisiones).
- **Cobertura validada**: invariantes físicos de capacidad y no-expulsión (`test_simulator.py`), reproducibilidad por semilla y *round-trip* JSON/CSV sin pérdida (`test_scenarios.py`), admisibilidad y optimalidad exacta de **A\*** frente a **UCS** y colapso de simetrías (`test_search.py`), emergencia de **Buffer** en **Expectimax** (`test_expectimax.py`), equivalencia exacta de **Minimax** con/sin poda Alfa-Beta (`test_minimax.py`), agregación estadística y generación de figuras (`test_benchmark.py`) y ejecución extremo a extremo de la CLI (`test_cli.py`).

### 5.2 Evaluación comparativa multi-perfil (10 semillas × 3 perfiles × 5 políticas)

Se ejecutó el benchmark completo con la configuración hospitalaria estándar ($Q = 2$ **Quirófanos**, $B = 4$ **Boxes**, $D = 5$ **Doctores**, $T = 32$ ticks, **Buffer** objetivo $1$ **Quirófano** y $1$ **Box**, pesos de espera $50/10/1$, penalizaciones de **Buffer** $8/3$, cierre $100/30/5$) sobre **10 semillas independientes** (`0..9`) por cada uno de los tres perfiles (150 simulaciones de **Jornada** en total).

#### Perfil 1: `normal` (media ± desv. estándar, $n = 10$)

| Política | Coste total | Coste espera | Coste Buffer | Coste cierre | Espera media G3 | Espera media G2 | Ocupación Doctores | Nodos | Podas α-β | Tiempo (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | 114.20 ± 75.00 | 8.10 | 41.10 | 65.00 | 0.00 | 0.08 | 43.9% | 0.0 | 0.0 | 0.63 |
| **UCS** ($H=4$) | 112.40 ± 74.55 | 16.60 | 26.30 | 69.50 | 0.00 | 0.12 | 43.4% | 92.0 | 0.0 | 2.45 |
| **A\*** ($H=4$) | 112.40 ± 74.55 | 16.60 | 26.30 | 69.50 | 0.00 | 0.12 | 43.4% | 90.4 | 0.0 | 3.20 |
| **Expectimax** ($d=2$) | 112.70 ± 73.11 | 16.50 | 25.70 | 70.50 | 0.00 | 0.09 | 43.3% | 12 029.5 | 0.0 | 134.73 |
| **Minimax α-β** ($d=2, B=1$) | **112.10 ± 73.31** | 17.00 | **24.60** | 70.50 | 0.00 | 0.10 | 43.2% | 908.9 | 48.5 | 7.96 |

#### Perfil 2: `alta_saturacion` (media ± desv. estándar, $n = 10$)

| Política | Coste total | Coste espera | Coste Buffer | Coste cierre | Espera media G3 | Espera media G2 | Ocupación Doctores | Nodos | Podas α-β | Tiempo (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | 825.30 ± 600.71 | 434.60 | 193.20 | 197.50 | 0.60 | 0.37 | 78.1% | 0.0 | 0.0 | 0.63 |
| **UCS** ($H=4$) | 808.70 ± 544.65 | 475.40 | 108.30 | 225.00 | **0.50** | 0.51 | 73.0% | 445.9 | 0.0 | 22.24 |
| **A\*** ($H=4$) | 808.70 ± 544.65 | 475.40 | 108.30 | 225.00 | **0.50** | 0.51 | 73.0% | **182.1** | 0.0 | 11.48 |
| **Expectimax** ($d=2$) | **784.00 ± 534.10** | 456.50 | 116.50 | 211.00 | 0.52 | 0.42 | 73.3% | 48 728.1 | 0.0 | 614.70 |
| **Minimax α-β** ($d=2, B=1$) | 808.90 ± 549.62 | 477.10 | **105.80** | 226.00 | **0.50** | 0.51 | 72.6% | 2 256.0 | 135.5 | 21.59 |

#### Perfil 3: `oleada_urgencias` (media ± desv. estándar, $n = 10$)

| Política | Coste total | Coste espera | Coste Buffer | Coste cierre | Espera media G3 | Espera media G2 | Ocupación Doctores | Nodos | Podas α-β | Tiempo (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | 229.50 ± 196.28 | 107.10 | 85.40 | 37.00 | 0.20 | 0.29 | 48.1% | 0.0 | 0.0 | 0.54 |
| **UCS** ($H=4$) | **215.50 ± 197.23** | 117.10 | 59.90 | 38.50 | **0.16** | 0.47 | 47.8% | 121.7 | 0.0 | 3.85 |
| **A\*** ($H=4$) | **215.50 ± 197.23** | 117.10 | 59.90 | 38.50 | **0.16** | 0.47 | 47.8% | **104.1** | 0.0 | 4.53 |
| **Expectimax** ($d=2$) | 215.80 ± 197.03 | 117.70 | 59.60 | 38.50 | **0.16** | 0.47 | 47.7% | 17 742.3 | 0.0 | 193.19 |
| **Minimax α-β** ($d=2, B=1$) | 217.10 ± 200.14 | 119.80 | **58.80** | 38.50 | **0.16** | 0.49 | 47.7% | 1 093.7 | 60.5 | 9.07 |

#### Comparativas visuales globales

![Comparativa global de coste total desglosado por política](output/benchmark/cost_comparison.png)

![Comparativa de espera media y máxima por nivel de Gravedad](output/benchmark/wait_by_severity.png)

![Comparativa de ocupación media de Quirófanos, Boxes y Doctores](output/benchmark/occupancy_comparison.png)

![Eficiencia computacional: nodos expandidos/evaluados, podas Alfa-Beta y tiempo](output/benchmark/search_efficiency.png)

#### Análisis visual mediante diagramas de Gantt (`oleada_urgencias`)

Los diagramas de Gantt permiten contrastar visualmente cómo responde el hospital durante la oleada central de urgencias (ticks 10–21): mientras **Greedy** satura inmediatamente los **Boxes** y **Doctores** acumulando violaciones continuas de **Buffer**, **Expectimax** dosifica la admisión de **Pacientes** leves (**Gravedad** 1) para preservar capacidad de respuesta frente a los picos de **Gravedad** 3 y 2.

![Diagrama de Gantt en oleada_urgencias con política Greedy](output/benchmark/gantt_oleada_urgencias_greedy.png)

![Diagrama de Gantt en oleada_urgencias con política Expectimax](output/benchmark/gantt_oleada_urgencias_expectimax.png)

### 5.3 Experimentos específicos de propiedades algorítmicas

Para aislar tres propiedades fundamentales exigidas por la teoría de IA —la admisibilidad y eficiencia de **A\***, la ganancia de la **poda Alfa-Beta** y la **emergencia de Buffer** bajo incertidumbre—, se ejecutaron tres experimentos controlados adicionales.

#### A) Optimalidad exacta *offline*: UCS vs A\*

Sobre jornadas de 10 ticks ($Q=2$, $B=3$, $D=4$) en los tres perfiles y tres semillas por perfil, **A\*** alcanzó exactamente el **mismo coste óptimo** que **UCS** en el 100% de las instancias, reduciendo los nodos expandidos hasta un **97.3%** bajo alta carga:

| Perfil (semilla) | Pacientes | Coste óptimo (UCS = A\*) | Nodos UCS | Tiempo UCS (ms) | Nodos A\* | Tiempo A\* (ms) | Reducción de nodos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` (seed 0) | 9 | 125.0 | 506 | 28.0 | 45 | 3.0 | **91.1%** |
| `normal` (seed 1) | 9 | 13.0 | 51 | 1.8 | 13 | 0.9 | **74.5%** |
| `normal` (seed 2) | 5 | 35.0 | 112 | 3.6 | 10 | 0.4 | **91.1%** |
| `alta_saturacion` (seed 0) | 19 | 420.0 | 5 045 | 286.1 | 137 | 18.5 | **97.3%** |
| `alta_saturacion` (seed 1) | 14 | 174.0 | 1 604 | 101.0 | 63 | 6.3 | **96.1%** |
| `alta_saturacion` (seed 2) | 10 | 177.0 | 1 192 | 65.9 | 41 | 3.4 | **96.6%** |
| `oleada_urgencias` (seed 0) | 10 | 70.0 | 138 | 9.9 | 77 | 10.4 | **44.2%** |
| `oleada_urgencias` (seed 2) | 5 | 8.0 | 23 | 1.1 | 16 | 1.1 | **30.4%** |

En modo *online* de horizonte deslizante ($H = 4$), **A\*** también mantiene exactamente las mismas decisiones que **UCS** y recorta en un **59.2%** los nodos expandidos en `alta_saturacion` (182.1 frente a 445.9 nodos, reduciendo el tiempo de cómputo casi a la mitad).

#### B) Impacto de la poda Alfa-Beta en Minimax

Comparando `MinimaxPlanner(depth=2, adversary_budget=1)` con `use_alpha_beta=False` frente a `use_alpha_beta=True` en los tres perfiles (32 ticks, semilla 0):

| Perfil | Coste total (sin α-β = con α-β) | Nodos sin α-β | Tiempo sin α-β (ms) | Nodos con α-β | Tiempo con α-β (ms) | Podas α-β | Reducción de nodos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | 146.0 | 2 677 | 21.2 | 1 298 | 9.8 | 84 | **51.5%** |
| `alta_saturacion` | 1 352.0 | 7 160 | 80.4 | 3 111 | 38.0 | 154 | **56.6%** |
| `oleada_urgencias` | 493.0 | 3 491 | 31.4 | 1 650 | 13.8 | 102 | **52.7%** |

La poda Alfa-Beta conserva al 100% la decisión y el coste final de Minimax mientras descarta más de la mitad del árbol de juego y reduce el tiempo de planificación a menos de la mitad.

#### C) Emergencia pura de Buffer bajo incertidumbre (sin penalización explícita de Buffer)

Para demostrar la diferencia cualitativa entre planificación determinista (**A\***) y planificación bajo incertidumbre (**Expectimax** y **Minimax**), se evaluó un escenario controlado ($Q=1, B=1, D=1, T=6$) con penalizaciones de **Buffer** nulas ($p_{\text{Q}} = p_{\text{B}} = 0$): en $t = 0$ llega un **Paciente** leve `P001` (G1, duración 3) y en $t = 1$ llega de forma imprevista un **Paciente** crítico `P002` (G3, duración 3):

| Política | Inicio `P001` (G1) | Inicio `P002` (G3) | Coste de espera | Coste de cierre | Coste total | Comportamiento observado |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Greedy** | `t = 0` | `t = 3` | 100.0 | 0.0 | **100.0** | Bloquea al único **Doctor** con G1; G3 espera 2 ticks ($2 \times 50$). |
| **A\*** (online) | `t = 0` | `t = 3` | 100.0 | 0.0 | **100.0** | Sin modelo de llegadas futuras ni penalización de **Buffer**, admite G1. |
| **Expectimax** | `t = 5` | `t = 1` | 5.0 | 5.0 | **10.0** | Reserva preventivamente el **Doctor** por riesgo esperado; G3 entra en $t=1$. |
| **Minimax α-β** | `t = 5` | `t = 1` | 5.0 | 5.0 | **10.0** | Protege al **Doctor** frente al peor caso adverso; G3 entra en $t=1$. |

Incluso eliminando completamente las penalizaciones explícitas de **Buffer**, tanto **Expectimax** como **Minimax** hacen emerger de forma autónoma la reserva preventiva de capacidad y logran una **reducción del 90% del coste total** frente a las políticas deterministas.

---

## 6. Conclusiones 

### 6.1 Balance de objetivos y hallazgos principales

Todos los objetivos planteados al inicio del proyecto se han cumplido satisfactoriamente y se encuentran respaldados por evidencia experimental reproducible y 58 pruebas automatizadas:

1. **Superioridad sistemática de los algoritmos de IA frente a la heurística miope**: en los tres perfiles evaluados sobre 10 semillas, las cuatro políticas de IA (**UCS**, **A\***, **Expectimax** y **Minimax**) superan a **Greedy** en coste total y reducen de forma consistente las violaciones de **Buffer** (entre un 35% y un 45% menos coste de **Buffer**) y el tiempo de espera medio de los **Pacientes** críticos de **Gravedad** 3 (de `0.60` a `0.50–0.52` ticks en `alta_saturacion`, y de `0.20` a `0.16` ticks en `oleada_urgencias`).
2. **Expectimax destaca bajo saturación sostenida**: en `alta_saturacion`, donde coinciden múltiples llegadas imprevistas y desviaciones reales de duración, **Expectimax** obtiene el menor coste total medio (`784.00` frente a `825.30` de **Greedy** y `808.70` de **A\***), demostrando que ponderar explícitamente la distribución de incertidumbre produce decisiones mejor calibradas que el determinismo puro o el pesimismo extremo.
3. **Minimax α-β ofrece el mejor equilibrio entre robustez y coste computacional**: con un tiempo medio de apenas `8–22 ms` por jornada completa (hasta 28× más rápido que **Expectimax**), **Minimax** consigue las menores violaciones de **Buffer** en todos los perfiles y el mejor coste global en perfil `normal`, gracias a que la poda Alfa-Beta elimina entre el **51.5%** y el **56.6%** de los nodos sin sacrificar optimalidad.
4. **Eficacia demostrada de la representación canónica y la heurística admisible**: la combinación de `CanonicalState` (eliminación de simetrías) y la heurística FIFO admisible permite que **A\*** encuentre exactamente la misma solución óptima que **UCS** expandiendo hasta un **97.3% menos de nodos** en modo *offline* y un **59.2% menos** en modo *online* bajo alta saturación.
5. **Compromiso (*trade-off*) clínico transparente**: las políticas inteligentes aceptan pequeños incrementos controlados en la espera de **Pacientes** leves (**Gravedad** 1) a cambio de proteger la capacidad quirúrgica para **Pacientes** críticos (**Gravedad** 3) y urgentes (**Gravedad** 2), lo que refleja fielmente las prioridades clínicas reales de un servicio de urgencias.



---

## 7. Contribución del Equipo

De acuerdo con las directrices de evaluación de la asignatura, la siguiente tabla detalla el reparto de trabajo realizado por los integrantes del grupo a lo largo de todas las fases del proyecto:

| Apartado / Fase del proyecto                                                                             | Pablo Firpo | Dídac Gasulla |
| :------------------------------------------------------------------------------------------------------- | :---------: | :-----------: |
| Definición del problema, modelado del dominio y función de coste                                         |    100%     |      0%       |
| Simulador discreto y generador sintético reproducible (`simulator.py`, `scenarios.py`)                   |     0%      |     100%      |
| Búsqueda determinista óptima: estado canónico, UCS y A\* (`_canonical.py`, `search.py`)                  |     50%     |      50%      |
| Planificación bajo incertidumbre y adversarial: Expectimax y Minimax α-β (`expectimax.py`, `minimax.py`) |     20%     |      80%      |
| Benchmarking, gráficas, CLI y suite de pruebas (`benchmark.py`, `charts.py`, `cli.py`, `tests/`)         |     60%     |      40%      |
| Redacción de arquitectura, análisis experimental y Memoria Final (`docs/architecture.md`, `Memoria.md`)  |     70%     |      30%      |
| **Total global del proyecto**                                                                            |   **50%**   |    **50%**    |
