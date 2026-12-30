# Planificador y Simulador de Bloque Quirúrgico y Triaje de Urgencias

Status: ready-for-agent

## Problem Statement

Como estudiantes de la asignatura de Inteligencia Artificial (UB), necesitamos entregar el proyecto final comprometido en nuestra propuesta parcial: un sistema algorítmico en Python que planifique la asignación hospitalaria bajo incertidumbre y demuestre de forma empírica y reproducible el comportamiento de los algoritmos troncales de la asignatura (**A\***, **Expectimax** y **Minimax con poda Alfa-Beta**).

En un bloque quirúrgico y de urgencias real, los **Pacientes** llegan a lo largo de la **Jornada** con distintos niveles de **Gravedad** (1 a 3), compitiendo por un número limitado de **Quirófanos**, **Boxes** y **Doctores**. Una política ingenua que ocupa inmediatamente todos los recursos con **Pacientes** leves deja el hospital sin **Buffer** cuando llega un **Paciente** crítico de **Gravedad** 3 o cuando una intervención se alarga, provocando esperas inaceptables, colapsos y sobrecostes. Necesitamos una herramienta ejecutable, parametrizable y verificable que resuelva este problema, compare objetivamente las técnicas de IA y produzca las métricas, diagramas y visualizaciones requeridos para la memoria final.

## Solution

Construir un paquete Python limpio, bien comentado y respaldado por `numpy`, `matplotlib` y `pytest` (con entorno reproducible mediante archivo de requisitos) que combine:

1. **Un simulador discreto de Jornada** completamente configurable (número de **Quirófanos**, **Boxes**, **Doctores**, duración de la **Jornada**, tamaño del tick, objetivos de **Buffer** y pesos de penalización) que ejecuta el flujo no expulsivo de **Pacientes** según su **Gravedad** (3 → **Quirófano**, 2 → **Box**, 1 → **Sala de espera** → **Box**).
2. **Cinco políticas planificadoras comparables bajo la misma función de coste**: **Greedy** (referencia sin **Buffer**), **UCS** (`h=0`, búsqueda no informada), **A\*** (con heurística admisible y poda de estados simétricos/dominados, tanto en modo determinista offline como por horizonte deslizante), **Expectimax** (nodos de azar para variaciones de duración y llegadas urgentes) y **Minimax con poda Alfa-Beta** (adversario acotado para planificación defensiva).
3. **Un generador sintético reproducible y cargador de escenarios JSON/CSV**, con escenarios predefinidos (día normal, alta saturación, oleada de urgencias).
4. **Una interfaz de línea de comandos (CLI) y una suite de benchmarks con gráficas** (comparativas de coste, espera por **Gravedad**, ocupación, nodos expandidos/podados, tiempo de cómputo y diagramas de Gantt por **Quirófano** y **Box**) junto con documentación de arquitectura UML lista para incorporar en la memoria PDF final.

## User Stories

1. Como estudiante, quiero configurar el número de **Quirófanos**, **Boxes** y **Doctores** mediante parámetros de CLI, archivo de configuración o API Python, para poder probar desde hospitales pequeños hasta centros saturados sin modificar el código.
2. Como estudiante, quiero configurar la duración de la **Jornada** (por defecto 32 ticks de 15 minutos = 8 horas) y los **Doctores** requeridos por **Quirófano**, para adaptar la granularidad y la carga clínica del experimento.
3. Como estudiante, quiero que cada **Paciente** tenga un identificador único, una **Hora de llegada** discreta, un nivel de **Gravedad** (1, 2 o 3), una duración nominal y una duración real, para separar lo que conoce el planificador de lo que ocurre realmente durante la simulación.
4. Como estudiante, quiero que los **Pacientes** de **Gravedad** 3 se asignen únicamente a **Quirófanos** consumiendo **Doctores** del pool único, para modelar el acceso quirúrgico inmediato.
5. Como estudiante, quiero que los **Pacientes** de **Gravedad** 2 se asignen a **Boxes** con alta prioridad consumiendo un **Doctor**, para modelar la atención urgente no quirúrgica.
6. Como estudiante, quiero que los **Pacientes** de **Gravedad** 1 aguarden en la **Sala de espera** y pasen a un **Box** con un **Doctor** cuando el planificador decida admitirlos, para permitir que el algoritmo decida cuándo conservar **Buffer**.
7. Como estudiante, quiero que si llega un **Paciente** de **Gravedad** 3 o 2 y no hay **Quirófano**, **Box** o **Doctor** disponible, quede en espera prioritaria acumulando una penalización elevada por tick, para que el sistema nunca falle por saturación y cuantifique el impacto del colapso.
8. Como estudiante, quiero que una vez iniciada la atención de un **Paciente** en un **Quirófano** o **Box**, no pueda interrumpirse hasta finalizar, para garantizar realismo clínico (planificación no expulsiva).
9. Como estudiante, quiero que la función de coste sea compartida por todos los algoritmos e incluya esperas ponderadas por **Gravedad** (`50 / 10 / 1` por defecto), penalización blanda por romper el **Buffer** (`+8/tick` sin **Quirófano**+**Doctor** libre y `+3/tick` sin **Box**+**Doctor** libre) y penalización de cierre/horas extra (`100 / 30 / 5`), para comparar todas las técnicas en igualdad de condiciones.
10. Como estudiante, quiero poder ajustar todos los pesos de la función de coste y los objetivos de **Buffer**, para analizar la sensibilidad de las políticas ante distintos criterios hospitalarios.
11. Como estudiante, quiero contar con una política **Greedy** (admisión inmediata por prioridad 3 > 2 > 1 sin reservar **Buffer**), para tener una línea base ingenua frente a la cual demostrar el valor de los algoritmos de IA.
12. Como estudiante, quiero ejecutar **A\*** en modo determinista offline con una heurística admisible `h(n)` que acote inferiormente el coste de espera inevitable, para obtener la referencia óptima determinista en escenarios controlados.
13. Como estudiante, quiero ejecutar **UCS** (`h(n) = 0`) sobre exactamente los mismos escenarios que **A\***, para verificar empíricamente que **A\*** obtiene el mismo coste óptimo expandiendo significativamente menos nodos.
14. Como estudiante, quiero que **A\*** y **UCS** apliquen poda de estados simétricos o dominados (tratando **Quirófanos** y **Boxes** idénticos de forma canónica), para evitar la explosión combinatoria del factor de ramificación.
15. Como estudiante, quiero ejecutar **A\*** en modo horizonte deslizante (*receding horizon*) durante la simulación online, para evaluar cómo se comporta un planificador determinista cuando llegan urgencias imprevistas o cambian las duraciones reales.
16. Como estudiante, quiero ejecutar **Expectimax** en modo horizonte deslizante con nodos de azar que modelen variaciones discretizadas de duración (corta 20% / nominal 60% / prolongada 20%) y llegadas imprevistas de **Gravedad** 2 y 3, para comprobar cómo maximiza la utilidad esperada manteniendo **Buffer** de forma emergente.
17. Como estudiante, quiero ejecutar **Minimax con poda Alfa-Beta** en modo horizonte deslizante con un adversario acotado por presupuesto de eventos adversos (peor retraso o llegada de **Gravedad** 3), para obtener planificaciones defensivas de máxima resiliencia.
18. Como estudiante, quiero que **Expectimax** y **Minimax** admitan profundidad máxima configurable con evaluación heurística en nodos hoja, para mantener tiempos de cómputo tratables en cualquier escenario.
19. Como estudiante, quiero que **Minimax** registre el número de nodos evaluados y podados por Alfa-Beta, para incluir la eficiencia de la poda en el análisis experimental de la memoria.
20. Como estudiante, quiero generar escenarios sintéticos reproducibles fijando una semilla aleatoria y eligiendo perfiles predefinidos (`normal`, `alta_saturacion`, `oleada_urgencias`), para repetir experimentos exactos y validar tendencias estadísticas sobre múltiples semillas.
21. Como estudiante, quiero exportar e importar escenarios en formato JSON y CSV, para inspeccionar los datos de entrada, editar casos manuales y documentar instancias concretas en la memoria.
22. Como estudiante, quiero ejecutar una simulación individual desde la CLI eligiendo escenario, algoritmo y recursos (`--operating-rooms`, `--boxes`, `--doctors`, `--ticks`), obteniendo un resumen claro por consola en español.
23. Como estudiante, quiero ejecutar una suite de benchmarks desde la CLI que compare todos los algoritmos sobre uno o varios escenarios y semillas, guardando tablas de resultados en CSV/JSON.
24. Como estudiante, quiero generar automáticamente gráficas comparativas con `matplotlib` (coste total desglosado, espera media/máxima por **Gravedad**, ocupación de recursos, nodos expandidos UCS vs A\* y tiempo de cómputo), para insertarlas directamente en la memoria PDF.
25. Como estudiante, quiero generar diagramas de Gantt con `matplotlib` mostrando la ocupación temporal de cada **Quirófano** y **Box** (y los huecos de **Buffer**), para ilustrar visualmente las diferencias entre Greedy, A\*, Expectimax y Minimax en la presentación oral.
26. Como evaluador (profesor), quiero encontrar el código fuente en inglés con docstrings y comentarios claros en español, un README con instrucciones de instalación y ejecución y diagramas UML en Markdown, para poder corregir el proyecto y reproducir los resultados sin fricción.

## Implementation Decisions

- **Arquitectura modular y separación de responsabilidades**: El sistema se organiza en módulos cohesivos con responsabilidades claras:
  - **Modelo de dominio y configuración**: estructuras inmutables/dataclases para **Paciente**, configuración del hospital (completamente parametrizable en **Quirófanos**, **Boxes**, **Doctores**, **Jornada**, **Buffer** y pesos de coste), estado canónico del hospital (con representación ordenada de tiempos restantes por **Quirófano** y **Box** para eliminar simetrías de salas idénticas), acciones de decisión (combinaciones válidas de admisión desde las colas por **Gravedad** o espera/reserva de **Buffer**) y función de coste/transición determinista.
  - **Generación e I/O de escenarios**: generador sintético reproducible con semilla (`numpy.random.Generator` o `random.Random`), perfiles predefinidos (`normal`, `alta_saturacion`, `oleada_urgencias`) con tasas configurables de llegada y distribuciones discretizadas de duración, y serialización/deserialización en JSON y CSV.
  - **Motor de simulación**: ejecuta la **Jornada** tick a tick sobre un escenario y una política planificadora, aplicando las duraciones reales (ocultas al planificador hasta que ocurren), respetando estrictamente la no-expulsión y la capacidad de **Quirófanos**, **Boxes** y **Doctores**, y recopilando el historial completo de asignaciones (para Gantt), colas, violaciones de **Buffer**, métricas de búsqueda y coste total desglosado.
  - **Algoritmos de IA (interfaz común de planificador)**:
    - *Greedy*: política instantánea de referencia que admite en orden de **Gravedad** `3 > 2 > 1` mientras haya recurso y **Doctor** disponibles, sin reservar **Buffer**.
    - *Búsqueda heurística (UCS y A\*)*: cola de prioridad con `f(n) = g(n) + h(n)`, detección de estados repetidos por clave canónica y poda de acciones dominadas. La heurística admisible `h(n)` calcula una cota inferior exacta del coste de espera inevitable de los **Pacientes** en cola a partir del exceso de demanda frente a los recursos disponibles y los tiempos mínimos de liberación más tempranos, sin sumar términos no garantizados (como penalizaciones evitables de **Buffer**). Soporta ejecución offline (sobre todo el escenario conocido) y por horizonte deslizante (con horizonte configurable `H`).
    - *Expectimax*: búsqueda con límite de profundidad `d` alternando nodos Max (acciones de admisión/reserva) y nodos Chance (distribución discretizada de variación de duración en curso + llegadas imprevistas de **Gravedad** 2 y 3), evaluando nodos hoja mediante una función heurística rápida alineada con el coste acumulado.
    - *Minimax con poda Alfa-Beta*: misma estructura de decisiones y horizonte `d`, sustituyendo el nodo Chance por un nodo Min adversarial que selecciona el peor evento discreto disponible respetando un presupuesto máximo de eventos adversos en el horizonte (`adversary_budget`). Incorpora ordenación básica de movimientos para maximizar podas y contabiliza nodos evaluados y podas Alfa-Beta.
  - **Benchmarks y visualización**: corredor comparativo multi-algoritmo y multi-semilla con agregación estadística (`numpy`), exportación de métricas tabulares (JSON/CSV) y generación de figuras en PNG de alta resolución (`matplotlib`): gráficas comparativas de barras/cajas, curva de nodos UCS vs A\* y diagramas de Gantt por **Quirófano** y **Box**.
  - **CLI**: punto de entrada por subcomandos (`simulate`, `benchmark`, `generate`) con flags explícitas para modificar número de **Quirófanos**, **Boxes**, **Doctores**, duración de **Jornada**, objetivos de **Buffer**, algoritmo, horizonte/profundidad, semilla y ruta de escenario/salida.
- **Convención de idiomas y documentación**: Identificadores de código en inglés; docstrings, comentarios, textos de consola, títulos/leyendas de gráficas y documentación en español, respetando el vocabulario de `GLOSSARY.md`. Se incluirá documentación de arquitectura con diagramas UML en Mermaid (clases y flujo computacional) alineada con el ADR-0001 para facilitar la redacción de la memoria final.
- **Entorno y dependencias**: Entorno virtual local reproducible con `requirements.txt` especificando `numpy`, `matplotlib` y `pytest`.

## Testing Decisions

- **Criterio de buena prueba**: Los tests validan únicamente comportamiento observable externo y contratos matemáticos a través de las costuras públicas, sin inspeccionar estructuras privadas ni acoplarse a detalles internos de implementación.
- **Costura principal — Simulador de Jornada (`run_simulation`) y CLI**:
  - Invariantes físicos en todos los algoritmos: nunca se supera el número configurado de **Quirófanos**, **Boxes** ni **Doctores** en ningún tick; cada **Gravedad** entra únicamente en su recurso permitido; ninguna atención iniciada se interrumpe antes de su duración real.
  - Parametrización completa: verificar que modificar número de **Doctores**, **Boxes**, **Quirófanos**, **Jornada** y pesos altera el comportamiento y respeta los nuevos límites.
  - Emergencia del **Buffer**: en escenarios diseñados con llegada crítica de **Gravedad** 3 o 2 tras **Pacientes** leves de **Gravedad** 1, comprobar que Expectimax/Minimax reservan **Buffer** y reducen el coste total frente a Greedy.
  - Reproducibilidad e I/O: misma semilla produce exactamente el mismo escenario y resultado; round-trip JSON/CSV conserva todos los campos del escenario; el runner de benchmarks y generación de gráficas produce tablas y archivos PNG válidos sin errores.
- **Costura secundaria — Planificador determinista offline (`plan_offline`) y propiedades de búsqueda**:
  - Optimalidad: en instancias deterministas tratables, **A\*** y **UCS** producen exactamente el mismo coste mínimo.
  - Admisibilidad: para estados explorados, `h(n)` es siempre menor o igual que el coste óptimo restante real.
  - Eficiencia de búsqueda y poda: **A\*** expande `<=` nodos que **UCS**; **Minimax con poda Alfa-Beta** devuelve exactamente la misma utilidad que Minimax sin poda evaluando menos o igual número de nodos.
- **Arte previo**: Repositorio *greenfield* sin suite previa; se establecerá una suite desde cero con `pytest`.

## Out of Scope

- Especialización de **Doctores** por tipo de cirugía, turnos con descansos de personal o gestión de material esterilizado (simplificado deliberadamente según ADR-0001).
- Adaptación o descarga de datasets históricos de cirugía electiva de la OR-Library (reemplazado por generador sintético + JSON/CSV según ADR-0001).
- Interfaz gráfica web o de escritorio interactiva en tiempo real (basta con CLI + gráficas PNG y diagramas de Gantt exportados).
- Algoritmos de Aprendizaje por Refuerzo (RL) o Deep Learning (la propuesta parcial se centra en A\*, Expectimax y Minimax).
- Redacción íntegra del documento PDF final de la memoria y cálculo de porcentajes de participación de cada miembro del grupo (aunque se entregan diagramas UML, glosario, ADR y gráficas listas para incrustar).

## Further Notes

- Consultar `GLOSSARY.md` para mantener estricta consistencia terminológica en todo el código, docstrings y salidas.
- Consultar `docs/adr/0001-triage-and-receding-horizon-model.md` para la justificación de las decisiones de simplificación respecto a la entrega parcial (eliminación de especialidades, adopción del triaje 1–3 con **Boxes** y sustitución de OR-Library por el generador sintético), pensada para incluirse explícitamente en la memoria final.
- Recordar los requisitos formales de `AI_Projecte_Guidelines.pdf`: código bien comentado listo para empaquetar en `.zip` y métricas/diagramas claros para la defensa oral.
