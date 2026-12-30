# 07: Documentación para la memoria (README, diagramas UML en Mermaid y verificación final)

**What to build:** Documentación final en español lista para acompañar el `.zip` de entrega y facilitar la redacción de la memoria PDF: `README.md` con guía de instalación, uso de todos los subcomandos CLI y reproducción de resultados; documento de arquitectura con diagramas UML en Mermaid (clases y flujo computacional) coherente con `GLOSSARY.md` y el ADR-0001; revisión de comentarios/docstrings en español; y verificación completa de toda la suite de tests y generación de resultados de ejemplo.

**Blocked by:** 06 (Suite de benchmarks, gráficas comparativas y diagramas de Gantt)

**Status:** ready-for-agent

- [ ] `README.md` explica claramente la instalación con `pip` y `requirements.txt`, la estructura del proyecto, ejemplos de ejecución de `generate`, `simulate` y `benchmark` (incluyendo personalización de **Quirófanos**, **Boxes** y **Doctores**) y la referencia a `GLOSSARY.md` y ADR-0001.
- [ ] Existe un documento de arquitectura en Markdown con diagramas UML en Mermaid (diagrama de clases y diagrama de flujo computacional integrando A\*, Expectimax y Minimax) listos para incorporar en la memoria.
- [ ] Todo el código público dispone de docstrings y comentarios claros en español alineados con la terminología de `GLOSSARY.md`, manteniendo los identificadores en inglés.
- [ ] La suite completa de `pytest` pasa al 100% y una ejecución de ejemplo de `benchmark` produce tablas y gráficas limpias listas para el paquete `.zip` final.
