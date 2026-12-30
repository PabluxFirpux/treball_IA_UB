# 02: Generador sintético de escenarios e I/O en JSON/CSV

**What to build:** Generación sintética reproducible de escenarios hospitalarios (con semilla fija y perfiles predefinidos `normal`, `alta_saturacion` y `oleada_urgencias` que modelan tasas de llegada y duraciones nominales/reales discretizadas), exportación e importación en formatos JSON y CSV, subcomando CLI `generate`, soporte para cargar escenarios externos en `simulate`, y tests de reproducibilidad y *round-trip*.

**Blocked by:** 01 (Tracer bullet — Simulador de Jornada con política Greedy y CLI básica)

**Status:** ready-for-agent

- [ ] El generador sintético acepta semilla, perfil (`normal`, `alta_saturacion`, `oleada_urgencias`) y configuración de hospital, produciendo listas de **Pacientes** con **Hora de llegada**, **Gravedad** (1–3), duración nominal y duración real (corta/nominal/prolongada).
- [ ] Invocar el generador dos veces con la misma semilla y parámetros devuelve exactamente el mismo escenario.
- [ ] Los escenarios pueden guardarse y cargarse en JSON y CSV conservando íntegramente todos los atributos de **Pacientes** y metadatos de configuración (*round-trip* sin pérdida).
- [ ] La CLI expone el subcomando `generate` para crear archivos de escenario y `simulate` admite cargar un escenario desde JSON o CSV (permitiendo sobrescribir **Quirófanos**, **Boxes** y **Doctores** por flags).
- [ ] Los tests verifican reproducibilidad por semilla, validez de los tres perfiles predefinidos, *round-trip* JSON/CSV y ejecución exitosa mediante `run_simulation`.
