# Evaluación y monitorización (Sesión 16)

| | Golden set + arnés | Dashboard |
|---|---|---|
| Pregunta | ¿Estima **bien**? | ¿Qué está pasando en el servicio? |
| Cuándo | A propósito, a mano | Sobre el tráfico real |
| Coste | Llama al modelo real (no va en CI) | Gratis |

`ai-service/eval/` es lo de esta sesión (por HTTP contra el servicio en marcha). `ai-service/evals/`
son las evaluaciones en proceso de sesiones anteriores. `/health` no llama al modelo y queda fuera
de las métricas.

## Cómo se lanza

Desde la raíz del repo, en PowerShell:

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build
```

```powershell
cd ai-service
```

```powershell
uv run python eval/run_eval.py --limit 1
```

```powershell
uv run python eval/run_eval.py
```

```powershell
uv run python eval/dashboard.py
```

- Claves: `AI_SERVICE_TOKEN` y `ESTIMATE_API_KEY`, por variable de entorno; en el host se toman del
  `.env` de la raíz si no están definidas.
- URL: `http://localhost:8000` por defecto; otra con `--base-url` o `EVAL_BASE_URL`.
- Otras opciones: `--case <id>`, `--timeout` (600 s por defecto).
- El arnés no envía `idempotency_key` (devolvería respuestas guardadas), se frena a 8 peticiones
  por minuto y sale con código 1 si algún caso falla.
- Cada ejecución queda en `eval/reports/report-<fecha>-<hora>.json`, con los modelos usados.
- El dashboard lanza él mismo `docker compose logs` y escribe `eval/reports/dashboard.html`.
  `--since 1h` limita la ventana. Con `--log-file` admite UTF-8 y el UTF-16 de `>` en PowerShell 5.1.
- Necesita `LOG_FORMAT=json` en `.env`.

Dentro del contenedor (el informe queda dentro y se pierde al recrearlo):

```powershell
docker compose exec ai-service python eval/run_eval.py --base-url http://localhost:8000
```

## El golden set y su equivalencia con el enunciado

No existe `/v1/estimate`: se evalúa `POST /v1/estimate/from-transcript`.

| Enunciado | Aquí |
|---|---|
| `task_description` | `transcript` (100 caracteres o más) |
| `project_id` | no existe en este contrato |
| `expected_points` | `expected_engineer_days` (jornadas de 8 h) |
| `acceptable_range` | igual, en jornadas |
| `expected_sources_include` (ids de tarea) | `budget_id` (`TASK-…`), estable entre ingestas |
| respuesta `estimate_points` | `total_engineer_days` |
| abstención: `confidence < 0.3` | `confidence == "insufficient"` y sin cifra |

Las cifras salen del corpus `historical_task` (60 proyectos, 1543 tareas) y se fijaron antes de ver
ninguna respuesta: esperado = suma de la media de horas por proyecto de cada módulo pedido; rango =
suma de mínimos a suma de máximos. El detalle está en `notes` de cada caso.
`expected_sources_include` es informativo (`expected_source_hit`): no decide el aprobado.

## Cómo leer las métricas

| Métrica | Qué dice |
|---|---|
| `within_range_rate` | Fracción de estimaciones dentro del rango |
| `mean_absolute_error` | Jornadas de error, **solo** en los casos que dieron cifra (`null` si ninguno) |
| `abstention_correct` | Se abstuvo donde no había datos. Solo vale si además estima en los otros casos |
| `mean_latency_ms` / `p95_latency_ms` | Con 6 casos, la p95 es el caso más lento |

Un error HTTP o un timeout cuenta como caso fallado.

El dashboard lee un único evento por petición, `request_completed` (latencia hasta el último byte,
tokens, coste, estado), y muestra total y desglose por endpoint. Error = estado no 2xx.

## Puntos ciegos

- Una abstención o una estimación mala responde 200: el dashboard no mide calidad.
- En streaming, un fallo tras empezar la respuesta llega como evento SSE `error` con estado 200.
- El chunker *contextual* usa el SDK de Anthropic directamente y no suma tokens.
- El coste es una estimación con la tabla `MODEL_COSTS`; no aplica descuentos de caché ni el precio
  de contexto largo. Un modelo que no esté en la tabla cuenta 0.
- Una llamada que falla sin devolver `usage` cuenta 0 tokens.
- `model_calls` incluye las llamadas de embeddings.
- Los logs se pierden al recrear el contenedor: no hay histórico.
- El agente y los grafos están instrumentados, pero no se han probado con tráfico real en esta sesión.

## Resultados de la línea base (2026-12-26)

### Cambios necesarios para poder medir

OpenAI retiró `gpt-5` y `gpt-5-mini` el 2026-12-11 (todas las peticiones daban 502). Se usan los
reemplazos de su [página de deprecaciones](https://developers.openai.com/api/docs/deprecations):
`gpt-6.2-sol` y `gpt-6.1-terra`. Esos modelos obligan además a mandar `max_completion_tokens` y a
pedir la salida estructurada con `response_format` en vez de tools (`wrapper.py`). No cambian
prompts, esfuerzo de razonamiento, umbrales ni recuperación. **No son comparables con cifras
obtenidas con `gpt-5`.**

### Golden set, dos ejecuciones

| Métrica | Ejecución 1 | Ejecución 2 |
|---|---|---|
| Casos superados | 1 / 6 | 1 / 6 |
| `within_range_rate` | 0 % | 0 % |
| `mean_absolute_error` | sin dato | sin dato |
| `abstention_correct` | sí | sí |
| `mean_latency_ms` | 8452 | 7809 |
| `p95_latency_ms` | 9381 | 8867 |
| Coste (suma de los logs) | $0.0549 | $0.0546 |

Informes: `report-20261226-120254.json` y `report-20261226-120342.json`.

**Casos que fallan:** los cinco de estimación (001 a 005), en las dos ejecuciones, todos con
`confidence: "insufficient"` y sin cifra. El 006 (aviónica) pasa, pero no demuestra nada: el sistema
se abstiene siempre.

**Causa probable:** la compresión de la aumentación (`extract_key_points`, en
`generation/rag/quality/augmentation.py`, activa con `AUGMENTATION_COMPRESS=true`) solo conserva las
líneas que tienen algún dígito. De cada tarea histórica sobreviven dos:

```text
[Client sector: industrial | Year: 2022 | Main tech: java_spring]
Estimated hours: 33
```

Se pierden `Module`, `Component` y `Description`. El modelo recibe horas sin saber de qué son, y lo
dice en su `reasoning` ("estimated hours without task names, descriptions, or deliverables").
La pérdida está comprobada ejecutando la función; que corregirla baste para acertar **no está
comprobado** (queda para el directo).

**Jornada sin definir:** el prompt no dice cuántas horas tiene un día (`prompt_builder.py`), igual
que en la solución del profesor. En estos resultados **no se puede observar**, porque no hubo ninguna
cifra. Puede aparecer en cuanto el modelo vuelva a estimar.

### Dashboard

![Dashboard](../ai-service/eval/reports/dashboard.png)

Ventana con las dos ejecuciones, un 401, un 422 y una petición de streaming:

| Endpoint | Peticiones | Errores | Media | p95 | Coste/petición | Coste total | Tokens ent. / sal. |
|---|---|---|---|---|---|---|---|
| `/v1/estimate/from-transcript` | 14 | 2 (14 %) | 6.97 s | 9.38 s | $0.0078 | $0.1095 | 32 268 / 6 013 |
| `/api/v1/estimate/stream` | 1 | 0 | 3.72 s | 3.72 s | $0.0004 | $0.0004 | 2 556 / 75 |
| `/api/v1/config/models` | 2 | 0 | 0.01 s | 0.01 s | $0 | $0 | 0 / 0 |
| **Total** | 17 | 2 (11.8 %) | 5.96 s | 9.38 s | $0.0065 | $0.1099 | 34 824 / 6 088 |

Los 2 errores son el 401 y el 422 provocados. Quedan fuera los 502 del arreglo de modelos y la prueba
de un caso.

**Señal que más llama la atención:** cada estimación cuesta unos $0.009 y 8 s y responde 200, pero no
entrega ninguna cifra. El dashboard se ve sano mientras el producto no sirve: sin el golden set no
se habría detectado.

## Pendiente

- Los valores por defecto de `config.py` y `AVAILABLE_MODELS` siguen nombrando `gpt-5` y
  `gpt-5-mini`: solo `.env` y `.env.example` apuntan a los reemplazos. Por eso el selector de modelos
  y el override de `/v1/estimate/agent` aún no admiten `gpt-6.x`.
