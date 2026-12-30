# 06: Suite de benchmarks, gráficas comparativas y diagramas de Gantt (matplotlib)

**What to build:** Runner experimental accesible desde la CLI (`benchmark`) que compara todas las políticas (**Greedy**, **UCS**, **A\***, **Expectimax**, **Minimax**) sobre múltiples escenarios y semillas, agrega estadísticas con `numpy`, exporta tablas de resultados en JSON/CSV y genera automáticamente figuras PNG con `matplotlib` (coste total desglosado, tiempos de espera por **Gravedad**, ocupación de **Quirófanos**/**Boxes**, nodos expandidos UCS vs A\* y podas Alfa-Beta, tiempo de cómputo y diagramas de Gantt por **Quirófano** y **Box**), verificado con tests extremo a extremo.

**Blocked by:** 02 (Generador sintético de escenarios e I/O en JSON/CSV), 03 (Búsqueda determinista — UCS y A* con heurística admisible), 04 (Planificador Expectimax), 05 (Planificador Minimax con poda Alfa-Beta)

**Status:** ready-for-agent

- [ ] El subcomando CLI `benchmark` permite seleccionar perfiles/escenarios, número de semillas, algoritmos y parámetros de hospital (`--operating-rooms`, `--boxes`, `--doctors`, `--ticks`) guardando resultados en un directorio de salida configurable.
- [ ] Exporta métricas agregadas (media y desviación estándar con `numpy`) y por ejecución en CSV y JSON: coste total y desglosado, espera media y máxima por **Gravedad**, ocupación de recursos, violaciones de **Buffer**, nodos expandidos/podados y tiempo de cómputo.
- [ ] Genera gráficas PNG en español listas para la memoria usando `matplotlib`: comparativa de costes, comparativa de esperas por **Gravedad**, eficiencia de búsqueda (nodos UCS vs A\* y tiempo de cómputo) y diagramas de Gantt por **Quirófano** y **Box** mostrando las asignaciones y huecos de **Buffer**.
- [ ] Los tests extremo a extremo ejecutan una comparativa reducida y verifican que se generan correctamente los archivos CSV/JSON y todas las imágenes PNG esperadas sin errores.
