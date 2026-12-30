# Bloque Quirúrgico y Triaje de Urgencias

Modelo de dominio para la asignación de **Pacientes** entrantes a **Quirófanos**, **Boxes** y **Sala de espera** bajo capacidad limitada de **Doctores** y reserva preventiva de **Buffer**.

## Lenguaje

**Paciente**:
Persona que llega al centro en una **Hora de llegada** concreta con un nivel de **Gravedad** asignado y una duración de atención requerida.
_Avoid_: Caso, intervención pendiente, usuario

**Hora de llegada**:
Instante discreto dentro de la **Jornada** en que un **Paciente** entra en el sistema y queda disponible para ser asignado o puesto en espera.
_Avoid_: Timestamp, turno de entrada

**Gravedad**:
Nivel clínico discreto del 1 al 3 que determina el espacio asistencial requerido y la prioridad del **Paciente**: 3 (crítico, requiere **Quirófano** inmediato), 2 (urgente, requiere **Box**) y 1 (leve, aguarda en **Sala de espera** hasta acceder a un **Box**).
_Avoid_: Prioridad, severidad, triaje

**Quirófano**:
Sala quirúrgica destinada a atender a un único **Paciente** de **Gravedad** 3 a la vez, consumiendo al menos un **Doctor** durante toda la intervención.
_Avoid_: Sala, sala de operaciones, OR

**Box**:
Espacio de atención urgente destinado a un único **Paciente** de **Gravedad** 2 o 1 a la vez, consumiendo un **Doctor** mientras está ocupado.
_Avoid_: Cubículo, camilla, sala intermedia

**Sala de espera**:
Espacio sin límite estricto de capacidad donde aguardan los **Pacientes** de **Gravedad** 1 (y, en situación de saturación, cualquier **Paciente** pendiente de plaza) hasta que se les asigna un **Box** o **Quirófano**.
_Avoid_: Cola general, recepción

**Doctor**:
Facultativo intercambiable (sin especialización) perteneciente a un conjunto común; cada **Quirófano** o **Box** activo ocupa uno o más **Doctores** durante la atención.
_Avoid_: Equipo médico, cirujano especialista, facultativo

**Buffer**:
Margen de capacidad reservado intencionadamente manteniendo algún **Quirófano** y/o **Box** libre (con **Doctor** disponible) para absorber la llegada imprevista de **Pacientes** de **Gravedad** 3 o 2 sin saturar el sistema.
_Avoid_: Reserva fija, margen duro

**Jornada**:
Ventana temporal acotada de operación del centro, dividida en pasos discretos, durante la cual llegan y se atienden **Pacientes** y al final de la cual se penalizan las atenciones no completadas o en horas extra.
_Avoid_: Turno, horizonte, simulación
