# Planificador y Simulador de Bloque Quirúrgico y Triaje de Urgencias

Sistema algorítmico en Python desarrollado para la asignatura de **Inteligencia Artificial (UB)** que modela, simula y compara políticas de planificación hospitalaria bajo incertidumbre.

El simulador gestiona la llegada discreta de **Pacientes** con **Gravedad** 1, 2 o 3 a lo largo de una **Jornada**, asignándolos de forma no expulsiva a **Quirófanos**, **Boxes** y **Sala de espera** bajo un pool único de **Doctores**, con reserva blanda de **Buffer** y una función de coste común para evaluar cinco políticas:

- **Greedy**: política ingenua de referencia (admite inmediatamente por **Gravedad** `3 > 2 > 1` sin reservar **Buffer**).
- **UCS** (*Uniform Cost Search*, `h(n) = 0`): búsqueda no informada óptima sobre estados canónicos.
- **A\***: búsqueda heurística con heurística admisible `h(n)` (disponible en modo determinista *offline* y en modo horizonte deslizante *online*).
- **Expectimax**: planificación bajo incertidumbre con nodos **Max** y **Chance** (variación discretizada de duración y llegadas imprevistas de **Gravedad** 2 y 3).
- **Minimax con poda Alfa-Beta**: planificación defensiva robusta con adversario acotado por presupuesto de eventos adversos (`adversary_budget`) y conteo de podas `α-β`.

---

## Requisitos e instalación

Se requiere **Python 3.11+** y las dependencias listadas en [`requirements.txt`](requirements.txt) (`numpy`, `matplotlib` y `pytest`).

### 1. Crear y activar el entorno virtual

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Instalar dependencias con `pip`

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Comprobar la instalación

```bash
pytest
python -m hospital_planner --help
```

---

## Estructura del proyecto

```text
treball_IA_UB/
├── GLOSSARY.md                     # Lenguaje ubicuo del dominio
├── README.md                       # Guía de instalación, uso y reproducción
├── requirements.txt                # Dependencias reproducibles (numpy, matplotlib, pytest)
├── pyproject.toml                  # Configuración de pytest
├── docs/
│   ├── architecture.md             # Arquitectura y diagramas UML en Mermaid
│   └── adr/
│       └── 0001-triage-and-receding-horizon-model.md  # Decisión de modelado respecto a la entrega parcial
├── hospital_planner/
│   ├── __init__.py                 # API pública del paquete
│   ├── __main__.py                 # Punto de entrada para `python -m hospital_planner`
│   ├── models.py                   # Modelos de dominio, configuración y estado canónico
│   ├── cost.py                     # Función de coste compartida (espera, Buffer, cierre/horas extra)
│   ├── planner.py                  # Protocolo `Planner` y política base `GreedyPlanner`
│   ├── simulator.py                # Motor de simulación discreta no expulsiva (`run_simulation`)
│   ├── scenarios.py                # Generador sintético reproducible e I/O JSON/CSV
│   ├── _canonical.py               # Primitivas canónicas compartidas por búsqueda y decisión
│   ├── search.py                   # Búsqueda determinista UCS y A* (offline y horizonte deslizante)
│   ├── expectimax.py               # Planificador Expectimax bajo incertidumbre
│   ├── minimax.py                  # Planificador Minimax con poda Alfa-Beta
│   ├── benchmark.py                # Runner multi-política, agregación con NumPy y exportación CSV/JSON
│   ├── charts.py                   # Gráficas comparativas y diagramas de Gantt con Matplotlib
│   └── cli.py                      # Interfaz de línea de comandos (`generate`, `simulate`, `benchmark`)
└── tests/
    ├── test_simulator.py           # Invariantes físicos, no-expulsión y costes exactos
    ├── test_scenarios.py           # Reproducibilidad por semilla y round-trip JSON/CSV
    ├── test_search.py              # Optimalidad UCS/A*, admisibilidad y simetría canónica
    ├── test_expectimax.py          # Nodos Chance, emergencia de Buffer y métricas
    ├── test_minimax.py             # Poda Alfa-Beta, equivalencia exacta y presupuesto adversarial
    ├── test_benchmark.py           # Agregación estadística, exportación y generación de PNGs
    └── test_cli.py                 # Pruebas extremo a extremo de todos los subcomandos CLI
```

---

## Uso de la CLI

El paquete se ejecuta mediante `python -m hospital_planner <subcomando>`. Dispone de tres subcomandos: `generate`, `simulate` y `benchmark`.

### 1. Generar escenarios reproducibles (`generate`)

Permite crear instancias sintéticas reproducibles fijando un perfil (`normal`, `alta_saturacion`, `oleada_urgencias`) y una semilla, exportándolas en formato `.json` o `.csv`:

```bash
# Escenario normal (JSON) con recursos por defecto (2 Quirófanos, 4 Boxes, 5 Doctores, 32 ticks)
python -m hospital_planner generate \
  --profile normal \
  --seed 42 \
  --output output/escenario_normal.json

# Escenario de oleada de urgencias (CSV) personalizando Quirófanos, Boxes y Doctores
python -m hospital_planner generate \
  --profile oleada_urgencias \
  --seed 7 \
  --operating-rooms 3 \
  --boxes 5 \
  --doctors 7 \
  --doctors-per-or 2 \
  --ticks 32 \
  --output output/escenario_oleada.csv
```

### 2. Simular una Jornada individual (`simulate`)

Ejecuta una política concreta sobre un escenario guardado (`.json` o `.csv`) o sobre el escenario de demostración integrado, mostrando por consola un resumen completo en español:

```bash
# Simulación con política Greedy sobre el escenario por defecto
python -m hospital_planner simulate --policy greedy

# Simulación con A* (horizonte deslizante H=4) cargando escenario y ajustando recursos
python -m hospital_planner simulate \
  --scenario output/escenario_normal.json \
  --policy astar \
  --horizon 4 \
  --operating-rooms 2 \
  --boxes 4 \
  --doctors 5

# Simulación con Expectimax ajustando profundidad y probabilidades de incertidumbre
python -m hospital_planner simulate \
  --scenario output/escenario_normal.json \
  --policy expectimax \
  --depth 2 \
  --duration-probs 0.20 0.60 0.20 \
  --arrival-prob-g3 0.15 \
  --arrival-prob-g2 0.25

# Simulación con Minimax con poda Alfa-Beta y presupuesto adversarial
python -m hospital_planner simulate \
  --scenario output/escenario_oleada.csv \
  --policy minimax \
  --depth 2 \
  --adversary-budget 1 \
  --operating-rooms 2 \
  --boxes 3 \
  --doctors 4
```

### 3. Ejecutar comparativas y generar gráficas (`benchmark`)

Compara múltiples políticas sobre uno o varios perfiles y múltiples semillas (o sobre un archivo de escenario concreto), exportando tablas estadísticas y figuras PNG de alta resolución:

```bash
# Benchmark completo sobre los 3 perfiles, 3 semillas y las 5 políticas
python -m hospital_planner benchmark \
  --profiles normal alta_saturacion oleada_urgencias \
  --seeds 3 \
  --seed-start 0 \
  --policies greedy ucs astar expectimax minimax \
  --operating-rooms 2 \
  --boxes 4 \
  --doctors 5 \
  --ticks 32 \
  --output-dir output/benchmark

# Benchmark rápido sobre un escenario personalizado sin generar imágenes PNG
python -m hospital_planner benchmark \
  --scenario output/escenario_normal.json \
  --policies greedy astar expectimax minimax \
  --no-charts \
  --output-dir output/benchmark_rapido
```

### Parámetros comunes de personalización del hospital

Todos los subcomandos aceptan las siguientes flags para adaptar la capacidad clínica y la función de coste sin modificar el código:

| Flag | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `--operating-rooms N` | Número de **Quirófanos** disponibles | `2` |
| `--boxes N` | Número de **Boxes** disponibles | `4` |
| `--doctors N` | Número total de **Doctores** en el pool común | `5` |
| `--doctors-per-or N` | **Doctores** requeridos por cada **Quirófano** activo | `1` |
| `--ticks N` | Duración de la **Jornada** en ticks | `32` (8 horas) |
| `--tick-minutes N` | Duración de cada tick en minutos | `15` |
| `--buffer-or N` | Objetivo de **Buffer** de **Quirófanos** libres con **Doctor** | `1` |
| `--buffer-boxes N` | Objetivo de **Buffer** de **Boxes** libres con **Doctor** | `1` |
| `--wait-weights G3 G2 G1` | Penalización de espera por tick según **Gravedad** | `50 10 1` |
| `--buffer-penalties Q B` | Penalización por tick sin **Buffer** de **Quirófano** y **Box** | `8 3` |
| `--closing-weights G3 G2 G1` | Penalización de cierre / horas extra según **Gravedad** | `100 30 5` |

Parámetros específicos de los planificadores en `simulate` y `benchmark`:

| Flag | Aplica a | Descripción | Por defecto |
| :--- | :--- | :--- | :--- |
| `--horizon H` | `ucs`, `astar` | Horizonte deslizante en ticks | `4` |
| `--depth D` | `expectimax`, `minimax` | Profundidad máxima de búsqueda | `2` |
| `--adversary-budget B` | `minimax` | Máximo de eventos adversos dentro del horizonte | `1` |
| `--no-alpha-beta` | `minimax` | Desactiva la poda Alfa-Beta (para comparar nodos) | Activada |
| `--duration-probs C N P` | `expectimax` | Probabilidades de duración corta, nominal y prolongada | `0.20 0.60 0.20` |
| `--arrival-prob-g3 P` | `expectimax` | Probabilidad por tick de llegada imprevista de **Gravedad** 3 | `0.15` |
| `--arrival-prob-g2 P` | `expectimax` | Probabilidad por tick de llegada imprevista de **Gravedad** 2 | `0.25` |

---

## Reproducción de resultados y gráficas para la memoria

Al ejecutar el subcomando `benchmark`, el directorio de salida (`--output-dir`, por defecto `output/benchmark`) recibe automáticamente:

- **Tablas de resultados**:
  - `runs.csv`: métricas detalladas de cada ejecución individual (`escenario × semilla × política`).
  - `summary.csv`: media y desviación estándar agregadas con `numpy` por perfil y política.
  - `benchmark_results.json`: volcado estructurado con la configuración exacta, ejecuciones y agregados.
- **Gráficas comparativas (`matplotlib`, 150 DPI)**:
  - `cost_comparison.png`: coste total desglosado (espera, **Buffer** y cierre/horas extra) con barras de error.
  - `wait_by_severity.png`: espera media y máxima de **Pacientes** por nivel de **Gravedad**.
  - `occupancy_comparison.png`: ocupación media (%) de **Quirófanos**, **Boxes** y **Doctores**.
  - `search_efficiency.png`: nodos expandidos/evaluados (UCS vs A\*), podas Alfa-Beta y tiempo de cómputo.
- **Diagramas de Gantt por política**:
  - `gantt_<politica>.png` (y, si hay varios perfiles, `gantt_<perfil>_<politica>.png` junto con las gráficas comparativas por perfil), ilustrando la ocupación temporal de cada **Quirófano** y **Box**, los huecos de **Buffer** preservados o violados y las intervenciones en horas extra.

Para verificar la optimalidad exacta *offline* entre **UCS** y **A\*** desde Python:

```python
from hospital_planner import HospitalConfig, generate_scenario, plan_offline

scenario = generate_scenario(
    profile="normal",
    seed=0,
    config=HospitalConfig(operating_rooms=2, boxes=3, doctors=4, shift_ticks=10),
)
ucs_res = plan_offline(scenario, use_heuristic=False)
astar_res = plan_offline(scenario, use_heuristic=True)
assert ucs_res.total_cost == astar_res.total_cost
print(f"Coste óptimo: {astar_res.total_cost:.2f} | Nodos UCS={ucs_res.nodes_expanded} vs A*={astar_res.nodes_expanded}")
```

---

## Verificación y tests

La suite completa de pruebas unitarias e integración se ejecuta con:

```bash
pytest -v
```

Valida invariantes físicos (capacidad de **Quirófanos**, **Boxes** y **Doctores**, no-expulsión y enrutamiento por **Gravedad**), exactitud de la función de coste, reproducibilidad por semilla e I/O JSON/CSV, optimalidad y admisibilidad de **A\*** frente a **UCS**, emergencia de **Buffer** en **Expectimax** y **Minimax**, equivalencia exacta de la poda Alfa-Beta y funcionamiento extremo a extremo de la CLI y la generación de gráficas.

---

## Documentación de dominio y arquitectura

- **Glosario del dominio**: [`GLOSSARY.md`](GLOSSARY.md) — definiciones canónicas de **Paciente**, **Hora de llegada**, **Gravedad**, **Quirófano**, **Box**, **Sala de espera**, **Doctor**, **Buffer** y **Jornada**.
- **Arquitectura y diagramas UML**: [`docs/architecture.md`](docs/architecture.md) — diagrama de clases y diagrama de flujo computacional en Mermaid listos para la memoria PDF.
- **Decisión de arquitectura (ADR-0001)**: [`docs/adr/0001-triage-and-receding-horizon-model.md`](docs/adr/0001-triage-and-receding-horizon-model.md) — justificación de la adopción del modelo de triaje 1–3 con horizonte deslizante y generador sintético respecto a la propuesta parcial.
