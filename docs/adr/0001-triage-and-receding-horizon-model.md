# Adopción del modelo de triaje 1–3 con horizonte deslizante y generador sintético

En la memoria parcial se planteaba una programación offline de cirugías electivas por especialidad médica usando instancias de la OR-Library. Para la entrega final adoptamos un modelo simplificado de urgencias y bloque quirúrgico con **Gravedad** 1–3, **Sala de espera**, **Boxes**, **Quirófanos**, un pool único de **Doctores** sin especialización y planificación por horizonte deslizante (*receding horizon*) sobre escenarios sintéticos y archivos JSON/CSV.

## Considered Options

- **Mantener programación offline de cirugías electivas + OR-Library**: descartado porque los datasets de OR-Library no modelan llegadas dinámicas con triaje 1–3, Boxes ni reservas dinámicas de buffer, y añadían complejidad de especialidades sin aportar valor a la comparación entre A\*, Expectimax y Minimax.
- **Horizonte deslizante con generador sintético + JSON/CSV (elegido)**: permite contrastar de forma limpia y reproducible cómo A\* (determinista), Expectimax (estocástico) y Minimax con poda Alfa-Beta (peor caso) deciden reservar **Buffer** ante incertidumbre en duraciones y llegadas urgentes.

## Consequences

- La memoria final deberá incluir una breve nota justificando la simplificación (eliminación de especialidades y sustitución de OR-Library por el generador sintético parametrizable) para mantener coherencia con la entrega parcial.
- El espacio de estados pasa a estar indexado por contadores de recursos y colas por **Gravedad**, reduciendo simetrías y haciendo tratables las búsquedas de A\*, Expectimax y Minimax.
