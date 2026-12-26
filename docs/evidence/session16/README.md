# Evidencias de la Sesión 16

Línea base del 2026-12-26. La explicación y el análisis están en [../../evaluation.md](../../evaluation.md).

| Fichero | Qué demuestra |
|---|---|
| [report-20261226-120254.json](report-20261226-120254.json) | Primera ejecución del golden set completo (1 de 6) |
| [report-20261226-120342.json](report-20261226-120342.json) | Segunda ejecución (1 de 6) |
| [dashboard.png](dashboard.png) | Captura del dashboard |
| [dashboard.html](dashboard.html) | El dashboard generado |
| [dashboard-terminal.txt](dashboard-terminal.txt) | El mismo resumen por terminal |
| [request_completed.log](request_completed.log) | Eventos por petición de los que sale el dashboard |
| [tests-y-ruff.txt](tests-y-ruff.txt) | `uv run pytest -v` y `uv run ruff check .` |

Los eventos y los resúmenes cubren desde las 11:02 UTC: las dos ejecuciones, un 401, un 422 y una
petición de streaming. Son copias: los originales de los informes y del dashboard están en
`ai-service/eval/reports/`.

![Dashboard](dashboard.png)
