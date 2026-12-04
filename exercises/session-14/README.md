# Sesión 14 — sistema multi-agente: supervisor, mínimo privilegio y revisión humana

Ejercicio: reorganizar el grafo lineal de la S13 en una estrella con supervisor, repartir las tools por agente (mínimo
privilegio que se hace cumplir), pausar para revisión humana cuando la estimación no es fiable y dejar una auditoría
reconstruible. Diseño, persistencia y limitaciones: [docs/sessions/14-multi-agent.md](../../docs/sessions/14-multi-agent.md).

Material de esta carpeta:

- `sample_transcript_edge_case.txt`: transcripción con requisitos sin precedente en el histórico (dispara la pausa).
- `sample_transcript_happy_path.txt`: transcripción de contraste, bien anclada en el histórico.
- `example_run_edge_case.txt`: informe de una ejecución real del script (`--memory --stub`, decisión `approve`):
  enrutado, auditoría, revisión humana y estimación final. Las horas son **horas de ingeniero**.

## Resumen alto nivel del cambio

**De dónde partíamos.** En la sesión 13 el flujo de estimación era una cadena fija: extraer requisitos → agrupar en
componentes → buscar presupuestos parecidos → calcular horas → validar. Siempre el mismo orden, decidido por el programador.

**La idea de la sesión 14.** Cambia quién decide qué pasa a continuación: ahora lo decide un modelo, el **supervisor**.
Es como un jefe de proyecto con cuatro especialistas:

| Especialista | Qué hace | Herramienta que puede usar |
|---|---|---|
| Extractor de requisitos | Lee la reunión y saca requisitos y componentes | Ninguna |
| Buscador | Busca proyectos antiguos parecidos | Solo buscar presupuestos |
| Generador | Calcula las horas | Solo la calculadora |
| Validador | Comprueba que cuadra y mide la confianza | Solo el validador |

El supervisor recibe un resumen corto del estado («ya hay componentes, aún no hay estimación…») y elige el siguiente
especialista; cuando el trabajo está hecho, elige terminar.

**Tres frenos para que no se descontrole.**

1. *Límite de pasos* (8): evita que el supervisor dé vueltas indefinidamente.
2. *Comprobación de sentido común*: si propone algo imposible (calcular antes de buscar) o repetir un especialista, se corrige.
3. *Plan B fijo*: si el LLM del supervisor falla, se sigue el orden clásico y el flujo termina igualmente.

**Mínimo privilegio.** Cada especialista solo puede usar su herramienta. Se comprueba en código antes de ejecutar: si
intenta otra, se bloquea (no se ejecuta) y queda anotado. Es como que el contable no pueda abrir la caja fuerte.

**Humano en el bucle.** Si la estimación no es fiable, el sistema se detiene y pregunta. Se pausa cuando la confianza es
baja, cuando algún componente se sale de lo que sugiere el histórico o cuando casi nada de lo pedido tiene precedente. La
confianza la calcula el código, no el LLM diciendo «estoy seguro». La persona puede **aprobar**, **ajustar** las horas o
**rechazar**. La ejecución queda guardada en la base de datos, así que se puede volver más tarde y continuar.

**Auditoría.** Cada acción (llamadas al modelo, uso de herramientas, bloqueos y la decisión humana) queda registrada con
un resumen, de modo que se puede reconstruir qué pasó paso a paso; en Logfire se ve como una traza.

**Qué se entrega.** El motor (supervisor, cuatro agentes y puerta humana); tres endpoints (arrancar, ver estado y
reanudar; reanudar dos veces da `409`, para que sea seguro); un tercer modo en Streamlit con el formulario de revisión; un
script y tests que no gastan llamadas al LLM; y la documentación con un ejemplo de ejecución real.

**Idea para quedarse.** Un grafo fijo es lo correcto cuando el proceso siempre es igual. Un supervisor solo compensa si el
orden puede variar, y cuesta más (una llamada al LLM por decisión). Por eso lleva frenos y plan B: dejar decidir al modelo,
pero con barandillas.

## Qué se ha hecho

- **Nivel 1**: `app/domain/graph/supervisor/` con un supervisor hecho a mano (`StateGraph` + `Command`, sin
  `create_supervisor`) y cuatro agentes como funciones puras `async def agent(state, deps) -> dict`. El estado hereda del
  de la S13 y añade dos acumuladores con **clave** (idempotentes ante `interrupt()`): `agent_contributions` y
  `routing_history`.
- **Nivel 2**: `human_review_gate` pausa con `interrupt()` solo cuando hay una señal (ver condiciones) y se reanuda con
  `approve` / `adjust` / `reject`. Tres endpoints (`start`, `resume`, `state`) y un tercer modo en Streamlit.
- **Nivel 3**: `guarded_dispatch` comprueba la allowlist **antes** de ejecutar; una tool denegada no se ejecuta y queda
  registrada. Cada acción emite un evento structlog `agent_action` con las mismas claves.

Sin dependencias nuevas ni tools de negocio nuevas: se reparten `search_budgets`, `calculate_estimate` y
`validate_estimate` de la S12. El grafo de la S13 y `POST /v1/estimate/graph` no cambian.

## Privilegios por agente

| Agente | Tools permitidas |
|---|---|
| `requirements_extractor` | ninguna (solo el modelo) |
| `budget_searcher` | `search_budgets` |
| `estimate_generator` | `calculate_estimate` |
| `coherence_validator` | `validate_estimate` |
| `supervisor` | ninguna: solo enruta |

## Cuándo se pausa

El validador escribe hechos y la puerta decide. Pausa si se cumple **alguna**:

| Condición | Umbral (variable de entorno) |
|---|---|
| Confianza baja (`fracción anclada − 0,15 × issues`) | `SUPERVISOR_CONFIDENCE_THRESHOLD` = 0,6 |
| Algún componente fuera de `[min(refs)/F, max(refs)·F]` | `SUPERVISOR_OUT_OF_RANGE_FACTOR` (F) = 1,5 |
| Transcripción sin precedente (`ancladas/total` baja) | `SUPERVISOR_MIN_GROUNDED_RATIO` = 0,5 |

Otras variables: `SUPERVISOR_ROUTER_MODEL` (por defecto el mismo que `GRAPH_EXTRACTION_MODEL`) y
`SUPERVISOR_MAX_STEPS` (8). Se reutiliza `GRAPH_ENABLED`.

## Cómo ejecutarlo

Necesita `OPENAI_API_KEY` en el `.env` (las llamadas al LLM son reales; el retrieval con `--stub` es simulado).

```powershell
# Local, sin Postgres: MemorySaver + retrieval simulado. Arranca, se pausa, reanuda con la decisión e imprime el informe
uv run python scripts/run_supervisor_s14.py --memory --stub --decision approve --out exercises/session-14/example_run_edge_case.txt

# Contraste: la transcripción bien anclada no se pausa
uv run python scripts/run_supervisor_s14.py exercises/session-14/sample_transcript_happy_path.txt --memory --stub

# Nivel 3: una denegación real (el script inyecta una llamada prohibida) -> fila [DENIED] en el AUDIT TRAIL
uv run python scripts/run_supervisor_s14.py --memory --stub --violate

# Otras decisiones humanas
uv run python scripts/run_supervisor_s14.py --memory --stub --decision adjust --note "subo un 10 %"
uv run python scripts/run_supervisor_s14.py --memory --stub --decision reject --note "fuera de alcance"
```

Flags: `transcript` (por defecto, el edge case), `--memory`, `--stub`, `--decision approve|adjust|reject`, `--note`,
`--violate`, `--estimation-id` y `--out`. El informe imprime **ROUTING TRACE**, **AUDIT TRAIL**, **HUMAN REVIEW**, la
estimación final, el `status` y el `thread_id` (`s14:<estimation_id>`).

En Docker (Linux, Postgres real con el corpus ingerido y checkpointer Postgres; el servicio se llama `ai_service`):

```powershell
docker compose up -d
docker compose exec ai_service python scripts/run_supervisor_s14.py --out exercises/session-14/example_run_edge_case.txt
```

En Windows el modo async de psycopg no funciona con el `ProactorEventLoop`; el script usa el selector loop, pero el
camino soportado para el checkpointer Postgres es Docker.

## Paseo HTTP del human-in-the-loop

Con la API en marcha (`docker compose up -d`) y `ESTIMATE_API_KEY` definida en tu sesión de PowerShell
(`$env:ESTIMATE_API_KEY = "<tu clave>"`; no la escribas en ficheros versionados):

```powershell
$h = @{ "X-API-Key" = $env:ESTIMATE_API_KEY }
$base = "http://localhost:8000/v1/estimate/supervisor"
$transcript = Get-Content exercises/session-14/sample_transcript_edge_case.txt -Raw -Encoding utf8

# 1) START -> 200 con status "awaiting_human_review" y pending_review.reasons
$body = @{ transcript = $transcript } | ConvertTo-Json
$run = Invoke-RestMethod -Method Post -Uri $base -Headers $h -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
$run.status; $run.pending_review.reasons; $id = $run.estimation_id

# 2) STATE -> la pausa sobrevive (persistida en el checkpoint)
Invoke-RestMethod -Uri "$base/$id/state" -Headers $h | Select-Object status, paused

# 3) RESUME -> continúa hasta el final con la decisión humana
$decision = @{ decision = "approve"; note = "revisado con el cliente" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/$id/resume" -Headers $h -ContentType "application/json" -Body $decision | Select-Object status, human_decision

# 4) RESUME otra vez -> 409: ya no hay nada pendiente
try { Invoke-RestMethod -Method Post -Uri "$base/$id/resume" -Headers $h -ContentType "application/json" -Body $decision }
catch { $_.Exception.Response.StatusCode.value__ }
```

Para ajustar: `decision = "adjust"` con `estimate_overrides = @{ components = @(@{ name = "<componente>"; hours = 120 }) }`
(`total_hours` se recalcula). Un `estimation_id` desconocido devuelve `404`; sin `X-API-Key`, `401`.

Desde Streamlit (`streamlit run streamlit_app.py` o el servicio `frontend`), el modo **Multi-agente (revisión humana)**
hace lo mismo: botones para cargar los dos ejemplos, formulario Aprobar / Ajustar / Rechazar con la tabla editable de
horas, y «Recuperar estado» con un `estimation_id` escrito a mano.

## Reconstruir una ejecución desde el log

Cada acción emite `agent_action` con `estimation_id`, `step`, `agent`, `action`, `tool`, `outcome`, `args_digest` y
`result_summary`; las denegaciones emiten además `agent_privilege_denied`. Con `APP_ENV=production` el log es JSON:

```powershell
docker compose logs ai_service --no-log-prefix | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } |
  Where-Object { $_.event -eq "agent_action" -and $_.estimation_id -eq "<id>" } |
  ForEach-Object { "{0} {1} {2} {3} {4}" -f $_.step, $_.agent, $_.tool, $_.outcome, $_.result_summary }
```

En desarrollo (consola legible) basta filtrar por texto: `docker compose logs ai_service | Select-String "<id>"`.

## Ver la traza en Logfire

1. `LOGFIRE_TOKEN` (de **escritura**) solo en tu `.env` local; sin token no se exporta nada.
2. Ejecuta el script (o la API). El script abre un span raíz `supervisor_s14_run` que agrupa el arranque y la reanudación
   en **una** traza, con los spans `supervisor: route`, `agent: <nombre>` y `gate: human_review_gate`.
3. En el *Live view* de Logfire busca `supervisor_s14_run` (o filtra por `estimation_id`), abre la traza y comprueba que
   se ven los cinco `supervisor: route`, los cuatro `agent: …` y el gate. Con la API cada petición es una traza propia.
