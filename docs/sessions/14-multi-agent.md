# Sesión 14 — sistema multi-agente: supervisor, mínimo privilegio y revisión humana

El grafo lineal de la sesión 13 se **reorganiza en una estrella**: un *supervisor* decide qué especialista actúa a
continuación, cada especialista solo puede usar su propia tool, y cuando la estimación no es fiable la ejecución se
**pausa** para que una persona la apruebe, la ajuste o la rechace. El grafo de la S13 (`POST /v1/estimate/graph`) y el
resto de endpoints no cambian: lo nuevo convive con lo anterior.

Endpoints (`X-API-Key` = `ESTIMATE_API_KEY`), todos bajo `/v1/estimate/supervisor`. Las horas son **horas de ingeniero**.

| Verbo | Ruta | Para qué |
|---|---|---|
| `POST` | `/v1/estimate/supervisor` | Arranca una ejecución. Termina con la estimación o se pausa (`awaiting_human_review`). 5/min |
| `POST` | `/v1/estimate/supervisor/{estimation_id}/resume` | Reanuda con la decisión humana. `404` hilo inexistente, `409` nada pendiente. 10/min |
| `GET` | `/v1/estimate/supervisor/{estimation_id}/state` | Foto del checkpoint: recupera una pausa más tarde. 60/min |

## El grafo

```
        START
          │
          ▼
   ┌─▶ supervisor ──Command(goto)──┬──▶ requirements_extractor ──┐
   │                               ├──▶ budget_searcher ─────────┤
   │                               ├──▶ estimate_generator ──────┤
   └──────── aristas de vuelta ────┼──▶ coherence_validator ─────┘
                                   └──▶ human_review_gate ──▶ END
```

Las aristas `supervisor → {agentes, gate}` **no están en la definición del grafo**: las dibuja `Command(goto=…)` en
ejecución (se declaran en `destinations=` para que la compilación y los diagramas las conozcan). Estáticas hay seis:
`START → supervisor`, las cuatro de vuelta `agente → supervisor` y `human_review_gate → END`.

| Agente | Qué hace | Tool permitida |
|---|---|---|
| `supervisor` | Elige el siguiente agente (o `finish`) | ninguna: solo enruta |
| `requirements_extractor` | Dos llamadas estructuradas de la S13: transcripción → requisitos → componentes | ninguna (solo el modelo) |
| `budget_searcher` | Una llamada a `search_budgets` por componente; un fallo es *soft* y va a `errors` | `search_budgets` |
| `estimate_generator` | Calcula con `calculate_estimate` y produce un `AgentEstimate` (misma forma que la S13) | `calculate_estimate` |
| `coherence_validator` | `validate_estimate` y escribe **hechos**: `validation`, `confidence`, `out_of_range`, `grounded_components` | `validate_estimate` |

No se han creado tools de negocio: se **reparten** las tres de la S12 (`make_search_budgets`, `calculate_estimate`,
`validate_estimate`).

## Dónde vive cada pieza

| Pieza | Ruta |
|---|---|
| Estado (`SupervisorState` hereda de `EstimationState`; reducers con clave) | `app/domain/graph/supervisor/state.py` |
| Tabla de privilegios, `PrivilegeViolation`, `guarded_dispatch`, auditoría | `app/domain/graph/supervisor/privilege.py` |
| Los cuatro agentes | `app/domain/graph/supervisor/agents.py` |
| Supervisor (`Command` + tres frenos) | `app/domain/graph/supervisor/supervisor.py` |
| Puerta humana (`review_reasons`, `human_review_gate`) | `app/domain/graph/supervisor/gate.py` |
| Cableado de la estrella | `app/domain/graph/supervisor/build.py` |
| `SupervisorDecision` | `app/domain/graph/schemas.py` |
| Contrato HTTP | `app/domain/schemas/supervisor_estimation.py`, `app/api/routers/estimate_supervisor.py` |
| Arranque (`app.state.supervisor_graph`) | `app/api/graph_runtime.py` |
| Cliente | `streamlit_app.py` (tercer modo) |
| Script | `scripts/run_supervisor_s14.py` |

Los colaboradores entran por `GraphDependencies` (nada de `from app.dependencies import …` en el dominio); respeta
[ARCHITECTURE.md](../../ARCHITECTURE.md).

## El enrutado: del modelo, pero enjaulado

El supervisor llama al LLM (`SUPERVISOR_ROUTER_MODEL`, vía `deps.llm_wrapper` en un hilo) con un **resumen factual y
corto** del estado (recuentos y qué existe; nunca la transcripción) y recibe un `SupervisorDecision`
(`next_agent` como `Literal` + `reason`). Tres frenos deterministas deciden si la elección sobrevive:

1. **Presupuesto de pasos** (`SUPERVISOR_MAX_STEPS`, 8): al agotarse, termina (`source="limit"`).
2. **Guarda de legalidad**: no se va a un agente cuyas entradas aún no existen ni se repite uno que ya actuó. «Ya actuó»
   se mide con `routing_history`, **no** con que su salida esté vacía: una búsqueda que no encuentra nada dejaría
   `budget_matches` vacío y el router volvería a ella para siempre.
3. **Fallback determinista**: la escalera extractor → searcher → generator → validator → `finish` cuando el LLM falla
   o propone algo ilegal (`source="fallback"`). El grafo termina bien aunque el LLM esté caído.

`finish` se traduce a `goto="human_review_gate"`. Cada decisión deja una fila en `routing_history`
(`step`, `next_agent`, `reason`, `source`), un evento structlog `supervisor_route` y un span `supervisor: route`.

## La puerta humana (`gate.py`)

`review_reasons(state, settings)` es una **función pura** y pausa si se cumple **alguna** condición:

| Condición | Se dispara cuando |
|---|---|
| Confianza baja | `confidence < SUPERVISOR_CONFIDENCE_THRESHOLD` (0,6) |
| Fuera de rango histórico | algún componente sale de `[min(refs)/F, max(refs)·F]`, con `F = SUPERVISOR_OUT_OF_RANGE_FACTOR` (1,5) |
| Sin precedente | `grounded / total < SUPERVISOR_MIN_GROUNDED_RATIO` (0,5) |

La **confianza es determinista**: `fracción de componentes anclados − 0,15 × nº de issues`, acotada a [0, 1]. Nunca se
usa una confianza autoasignada por el LLM. El validador escribe los hechos; la puerta es dueña del veredicto, así que
se pueden mover los umbrales sin tocar el validador.

Si no hay razones, el gate sigue sin parar. Si las hay, lo **primero** que hace es `interrupt({...})` (con `gate`,
`estimation_id`, `reasons`, `confidence`, `threshold`, `estimate`, `validation` y `routing_history`); antes no escribe
nada en el estado ni en el log, porque **al reanudar el nodo se vuelve a ejecutar desde el principio**.

Decisión al reanudar (`{"decision", "estimate_overrides"?, "note"?}`):

- `approve` → `status="validated"`, estimación intacta.
- `adjust` → mezcla las horas corregidas por componente (`estimate_overrides.components[{name, hours}]`), **recalcula
  `total_hours`** y deja `validated`. Se conservan las referencias de cada componente.
- `reject` → la estimación se conserva tal cual (es evidencia) y `status="rejected"`.

La pareja «propuesta del sistema / decisión humana» queda en el estado: la propuesta en el checkpoint previo y en
`pending_review.proposed_estimate`; la decisión en `human_decision` y en una fila de auditoría `agent="human"`.

## Persistencia, pausa y reanudación

Los dos grafos comparten el `AsyncPostgresSaver` de la S13 (y su tabla de checkpoints). Por eso el `thread_id` del
supervisor es **`s14:<estimation_id>`**: el mismo `estimation_id` enviado a `/v1/estimate/graph` y a
`/v1/estimate/supervisor` no mezcla estados. `main.py` construye `app.state.supervisor_graph` junto al grafo de la S13;
si falla queda en `None` y los endpoints responden `503` sin tumbar el servicio. `GRAPH_ENABLED=false` lo desactiva.

- La respuesta de pausa es **200** con `status="awaiting_human_review"`, `estimate=null` y `pending_review`. El estado
  `awaiting_human_review` se **deriva** (`aget_state().next` no vacío), no se guarda.
- `GET …/state` lee el checkpoint: la pausa sobrevive a reinicios del servicio mientras el checkpointer sea Postgres.
- Una segunda reanudación devuelve **409**: ya no hay nada pendiente. Dos reanudaciones *simultáneas* de la misma
  pausa no están protegidas por un bloqueo (ver limitaciones).

## Idempotencia

`interrupt()` re-ejecuta el nodo al reanudar. Dos acumuladores usan **reducers con clave** en lugar de `operator.add`:

- `agent_contributions`, clave `(step, agent, action, args_digest)`. Incluye los argumentos porque el buscador llama a
  su tool una vez por componente en el mismo paso; sin ellos la segunda llamada pisaría a la primera.
- `routing_history`, clave `step` (una decisión por paso).

Es una red de seguridad, no una licencia: el gate llama a `interrupt()` antes de escribir nada. `supervisor_steps` no
tiene reducer a propósito (solo lo escribe el supervisor).

## Mínimo privilegio y auditoría (nivel 3)

`guarded_dispatch(agent, tool, args, *, step, estimation_id, registry)` comprueba `AGENT_PRIVILEGES` **antes** de
ejecutar. Una tool fuera de la allowlist **no se ejecuta**: devuelve `{"ok": False, "error": "privilege_denied"}` y una
fila con `outcome="denied"`, que acaba en `agent_contributions`. Una tool que lanza excepción se registra como
`outcome="error"` y no tumba el grafo.

Cada acción (llamada al modelo, tool, denegación, decisión humana) emite un evento structlog **`agent_action`** con
siempre las mismas claves: `estimation_id`, `step`, `agent`, `action`, `tool`, `outcome`, `args_digest` (SHA-256 corto
de los argumentos canónicos, nunca los argumentos) y `result_summary` (más `duration_ms`). Las denegaciones emiten además
`agent_privilege_denied` a nivel error. Reconstruir una ejecución desde el log:

```powershell
# Local (la consola de structlog en desarrollo; con APP_ENV=production la salida es JSON)
uv run python scripts/run_supervisor_s14.py --memory --stub 2>&1 | Select-String "agent_action|agent_privilege_denied|supervisor_route"

# Docker, con APP_ENV=production (JSON), filtrando por estimation_id
docker compose logs ai-service --no-log-prefix | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } |
  Where-Object { $_.event -eq "agent_action" -and $_.estimation_id -eq "<id>" } |
  ForEach-Object { "{0} {1} {2} {3} {4}" -f $_.step, $_.agent, $_.tool, $_.outcome, $_.result_summary }
```

Con `--violate`, el script inyecta **una** llamada no permitida (el buscador pide `calculate_estimate`) y se ve una fila
`[DENIED]` en el AUDIT TRAIL; esa llamada no existe en el código de producción.

## Logfire

Spans: `supervisor: route` (un por decisión, con `next_agent` y `source`), `agent: <nombre>` (uno por agente) y
`gate: human_review_gate`, más los de FastAPI, `httpx` y `asyncpg` de la S13. El script envuelve la ejecución en un span
raíz `supervisor_s14_run`, de modo que las dos mitades (arranque y reanudación) están en **una** traza. Con la API, cada
petición (`POST …/supervisor` y `POST …/resume`) es su propia traza: el `estimation_id` aparece como atributo de los
spans de agente. Ver los pasos para sacar el enlace en [exercises/session-14/README.md](../../ai-service/exercises/session-14/README.md).

## Limitaciones conocidas

- **Reanudaciones huérfanas**: una pausa que nadie reanuda se queda en el checkpoint indefinidamente (no hay caducidad
  ni limpieza), y dos `resume` simultáneos no están serializados (el segundo puede fallar con 502 en vez de 409).
- **Coste extra de enrutado**: una llamada de LLM por paso del supervisor (5 en una ejecución normal), latencia incluida,
  para decidir algo que la escalera determinista ya sabe. Es el precio de que el control de flujo sea del modelo; el
  presupuesto de pasos acota el peor caso.
- **No determinismo**: el router es un LLM sin `temperature` configurable (`LLMWrapper` no la expone). El no
  determinismo se acota con el schema `Literal`, la guarda de legalidad y el fallback; las horas salen de tools
  deterministas, así que dos ejecuciones pueden diferir en el *rastro* pero no en el cálculo.
- El generador **no consolida con LLM**: usa solo `calculate_estimate` (mediana por componente + 15 % de contingencia).
  Es reproducible y la confianza es creíble, pero no corrige a mano casos raros (para eso está la revisión humana).
- Los componentes sin referencias cuestan 0 h y el total es una cota inferior (se avisa en `notes`).
- El `adjust` solo corrige horas de componentes existentes; no añade ni quita componentes.
