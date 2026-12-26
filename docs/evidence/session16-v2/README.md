# Sesión 16, v2: sin compresión en la aumentación

2026-12-26. Único cambio respecto a la [línea base](../session16/README.md):
`AUGMENTATION_COMPRESS=false` en `.env`. Mismo golden set, modelos, prompts y umbrales.

| | Línea base 1 | Línea base 2 | v2 ejecución 1 | v2 ejecución 2 |
|---|---|---|---|---|
| Casos superados | 1/6 | 1/6 | 1/6 | 1/6 |
| Estimaciones con cifra (de 5) | 0 | 0 | 3 | 1 |
| `within_range_rate` | 0 % | 0 % | 0 % | 0 % |
| `mean_absolute_error` (solo casos con cifra) | sin dato | sin dato | 27,7 | 23,0 |
| `abstention_correct` | sí | sí | sí | sí |
| Latencia media / p95 | 8,5 / 9,4 s | 7,8 / 8,9 s | 24,1 / 41,4 s | 16,5 / 42,2 s |
| Coste (suma de los logs) | $0,055 | $0,055 | $0,132 | $0,101 |

| Caso | Rango esperado | v2 ejecución 1 | v2 ejecución 2 |
|---|---|---|---|
| 001 ecommerce | 15–24 | abstención | abstención |
| 002 clínica | 28–50 | 13 | 16 |
| 003 industrial | 27–51 | 13 | abstención |
| 004 finanzas | 35–49 | abstención | abstención |
| 005 mixto | 31–61 | 15 | abstención |
| 006 aviónica | abstención | abstención | abstención |

## Lectura

- **Confirmado:** sin compresión el modelo ve qué es cada tarea, la cita y en algunos casos estima.
- **No basta:** las cifras quedan por debajo del rango. En su `reasoning`, el modelo las describe como
  subtotales de lo que las fuentes cubren, no del proyecto entero, y cuando faltan partes se abstiene.
- **Causa probable de lo que falta:** la recuperación trae como mucho 10 fragmentos con una sola
  consulta, y no cubren todos los módulos pedidos. No comprobado.
- **Variabilidad:** el mismo caso da cifra en una ejecución y abstención en la otra.
- **Jornada sin definir:** el modelo asumió 8 horas en las respuestas revisadas; el prompt sigue sin
  decirlo.
- **Coste y latencia** suben: más texto de entrada, respuestas con tareas y la puerta anti-alucinación
  pasa a tener líneas que juzgar.

En el dashboard, la petición de streaming sale con 0 tokens porque repite la de la línea base y la
respondió la caché.

## Ficheros

- [report-20261226-125135.json](report-20261226-125135.json) y
  [report-20261226-125335.json](report-20261226-125335.json): las dos ejecuciones.
- [dashboard.png](dashboard.png), [dashboard.html](dashboard.html),
  [dashboard-terminal.txt](dashboard-terminal.txt) y [request_completed.log](request_completed.log):
  las dos ejecuciones más un 401, un 422 y un streaming.

![Dashboard](dashboard.png)
