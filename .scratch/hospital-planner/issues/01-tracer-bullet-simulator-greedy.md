# 01: Tracer bullet — Simulador de Jornada con política Greedy y CLI básica

**What to build:** Un primer corte vertical ejecutable y verificable de principio a fin: entorno Python reproducible con `numpy`, `matplotlib` y `pytest`; modelo de dominio completamente parametrizable (**Quirófanos**, **Boxes**, **Doctores**, **Jornada**, **Buffer**, pesos de coste y **Pacientes** con **Hora de llegada** y **Gravedad** 1–3); función de coste compartida; motor de simulación no expulsivo de **Jornada** (`run_simulation`); política **Greedy** de referencia; subcomando CLI `simulate` con flags para configurar los recursos y mostrar el resumen en español; y suite inicial de tests de invariantes físicos.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Existe un archivo de requisitos estándar (`numpy`, `matplotlib`, `pytest`) y un entorno virtual funcional donde `pytest` ejecuta en verde.
- [ ] El número de **Quirófanos**, **Boxes**, **Doctores**, duración de la **Jornada**, objetivo de **Buffer** y pesos de coste son completamente configurables por API Python y por flags de la CLI `simulate`.
- [ ] El simulador respeta el flujo clínico no expulsivo: **Gravedad** 3 entra en **Quirófano** consumiendo **Doctores**, **Gravedad** 2 entra en **Box** consumiendo un **Doctor**, **Gravedad** 1 aguarda en **Sala de espera** hasta entrar en un **Box** con un **Doctor**, y ninguna atención iniciada se interrumpe antes de su duración real.
- [ ] La política **Greedy** admite en orden de **Gravedad** 3 > 2 > 1 sin reservar **Buffer** y devuelve un resultado de simulación con el cronograma asignado, esperas por **Gravedad**, violaciones de **Buffer** y coste total desglosado.
- [ ] Los tests a través de `run_simulation` y la CLI verifican los invariantes de capacidad (nunca se exceden **Quirófanos**, **Boxes** ni **Doctores**), la parametrización dinámica de recursos y el cálculo exacto del coste acumulado y de cierre de **Jornada**.
