# Despliegue local (Sesión 15: microservicios con Docker Compose)

## Entregables del ejercicio

| Entregable del enunciado | Ruta en el repositorio |
|---|---|
| `ai-service/Dockerfile` | [ai-service/Dockerfile](../ai-service/Dockerfile) |
| `business-backend/Dockerfile` | [frontend/Dockerfile](../frontend/Dockerfile): Streamlit cumple el papel de frontend + backend de negocio (el enunciado permite stacks distintos de Rails) |
| `docker-compose.yml` | [docker-compose.yml](../docker-compose.yml) |
| `.env.example` | [.env.example](../.env.example) |
| `/health` | [ai-service/app/main.py](../ai-service/app/main.py) |
| Verificación del token | [ai-service/app/api/service_token.py](../ai-service/app/api/service_token.py) y [ai-service/tests/api/test_service_token.py](../ai-service/tests/api/test_service_token.py) |
| README de despliegue | [docs/deployment-local.md](deployment-local.md) (este documento) |
| Evidencias | [docs/evidence/](evidence/) |

## Topología

```
host :8501
   │
   ▼
frontend (Streamlit) ──X-Service-Token──► ai-service (FastAPI) ──► postgres (pgvector: relacional + vectorial)
                         red interna                 └──────────► redis (cachés CAG, idempotencia)
```

Solo `frontend` publica un puerto. `ai-service`, `postgres` y `redis` solo se alcanzan por nombre de
servicio dentro de la red del proyecto de Compose.

## Nomenclatura

| Pieza del enunciado | Carpeta | Servicio de Compose | Stack |
|---|---|---|---|
| Frontend + backend de negocio | `frontend/` | `frontend` | Streamlit (Python 3.12). Puerto **8501** (no 3000) |
| Servicio de IA | `ai-service/` | `ai-service` | FastAPI + Alembic (Python 3.12, uv). Puerto interno 8000 |
| Base de datos relacional | — | `postgres` | PostgreSQL 16 |
| Base de datos vectorial | — | `postgres` (la misma) | Extensión pgvector |
| Caché | — | `redis` | Redis Stack (RediSearch) |

Streamlit cumple el papel de frontend y de backend de negocio; no tiene datastore propio porque la
persistencia (sesiones, checkpoints) vive en el servicio de IA.

## Arranque

Requisitos: Docker Desktop con Docker Compose v2.20 o posterior. Desde la raíz del repositorio:

```powershell
Copy-Item .env.example .env
```

(`cp .env.example .env` en bash.) Rellena en `.env`:

- `OPENAI_API_KEY` (obligatoria: también para embeddings) y, si usas Claude, `ANTHROPIC_API_KEY`.
- `AI_SERVICE_TOKEN`: `python -c "import secrets; print(secrets.token_hex(32))"`.
- `RETRIEVAL_API_KEY` y `ESTIMATE_API_KEY` (la segunda la usa el modo multi-agente de la UI).

```powershell
docker compose build
```

```powershell
docker compose up
```

(`docker compose up -d` para dejarlo en segundo plano.) Las migraciones las aplica `ai-service` al
arrancar. La interfaz queda en http://localhost:8501.

> El corpus no se ingesta solo. En una instalación nueva:
> `docker compose run --rm ai-service python query_examples.py` (llama a OpenAI, coste mínimo).

## Las 5 comprobaciones

Comandos en PowerShell. La salida real de una ejecución está en [evidence/s15-checks.txt](evidence/s15-checks.txt).

### 1. Los cuatro servicios están arriba y sanos

```powershell
docker compose ps
```

Esperado: `ai-service`, `frontend`, `postgres` y `redis` en `Up ... (healthy)`. En la columna `PORTS`
solo `frontend` muestra un mapeo al host (`0.0.0.0:8501->8501/tcp`); en los demás aparece como mucho
el puerto interno (`8000/tcp`, `5432/tcp`, `6379/tcp`), sin `->`.

### 2. El frontend responde en el host

```powershell
curl.exe -s -i http://localhost:8501/_stcore/health
```

Esperado: `HTTP/1.1 200 OK` y cuerpo `ok`.

### 3. El servicio de IA no está expuesto y exige token

Desde el host **debe fallar** (no hay puerto publicado):

```powershell
curl.exe --max-time 3 http://localhost:8000/health
```

Esperado: `curl: (7) Failed to connect to localhost port 8000` (o `(28)` por timeout).

Desde dentro de la red responde:

```powershell
docker compose exec frontend python -c "import urllib.request;print(urllib.request.urlopen('http://ai-service:8000/health').read())"
```

Esperado: `b'{"status":"ok!","environment":"development","llm":"openai"}'`.

Una ruta protegida sin token da 401 y con token deja de darlo (el body vacío no pasa la validación:
422, sin llamar al LLM). El token se lee del entorno del contenedor y no se imprime:

```powershell
docker compose exec frontend python -c "import os,httpx;u='http://ai-service:8000/api/v1/estimate';print('sin token:',httpx.post(u,json={}).status_code);print('con token:',httpx.post(u,json={},headers={'X-Service-Token':os.environ['AI_SERVICE_TOKEN']}).status_code)"
```

Esperado:

```
sin token: 401
con token: 422
```

### 4. Una estimación recorre toda la cadena

Recorrido oficial: frontend → ai-service (con token) → pgvector → respuesta.

1. Deja los logs a la vista:

   ```powershell
   docker compose logs -f ai-service
   ```

2. En http://localhost:8501 elige el modo **Multi-agente (revisión humana)**.
3. Pega el contenido de
   [sample_transcript_happy_path.txt](../frontend/samples/sample_transcript_happy_path.txt) (o usa el
   botón **Cargar ejemplo: happy path**) y pulsa **Estimar con el supervisor**.

Requisitos: `ESTIMATE_API_KEY` en `.env` y el corpus de tareas ingerido. En una instalación nueva:
`docker compose run --rm ai-service python scripts/build_task_corpus.py --ingest-only` (solo
embeddings, coste mínimo).

Coste aproximado: menos de 0,01 USD con `gpt-4o-mini`.

Esperado en la UI: la estimación por componentes con sus referencias históricas. Si no es fiable, la
ejecución se pausa para revisión humana. En los logs:

```
supervisor_route ... next_agent=requirements_extractor
supervisor_route ... next_agent=budget_searcher
rag_retrieve_done ... collection=budget search_mode=vector ...
agent_action action=tool:search_budgets agent=budget_searcher ...
supervisor_route ... next_agent=estimate_generator
supervisor_route ... next_agent=coherence_validator
supervisor_route ... next_agent=finish
"POST /v1/estimate/supervisor HTTP/1.1" 200 OK
```

No debe aparecer ningún `service_token_rejected`.

Evidencia de una ejecución real: [resumen](evidence/s15-checks.txt),
[log completo](evidence/s15-check4-supervisor-logs.txt) y [captura de la UI](evidence/s15-check4-ui.png).

#### Comprobaciones complementarias

**Modo Formulario (stream).** Escribe una descripción de al menos 20 caracteres y pulsa **Estimar**
(una llamada a `gpt-4o-mini`). La UI muestra las fases, el coste y el prompt; en los logs,
`POST /api/v1/estimate/stream ... 200`, `llm_call_started ... cache_hit=False`, `llm_call_completed` y
`POST /api/v1/estimate/prompt-preview ... 200`. Repetir la misma petición la sirve desde Redis
(`cache_hit=True`).

**`POST /api/v1/estimate`** (bloqueante, sin caché ni pgvector), con el token desde el contenedor del
frontend y sin usar la UI:

```powershell
docker compose exec frontend python -c "from api_client import build_client;from settings import get_settings;r=build_client(get_settings()).post('/api/v1/estimate',json={'description':'Portal web de reservas para un gimnasio con pagos online','project_type':'web_saas','detail_level':'summary','output_format':'phases_table'},timeout=90);print(r.status_code,r.json())"
```

Para ver que `ai-service` consulta pgvector sin coste (vecinos de un embedding ya almacenado):

```powershell
docker compose exec postgres psql -U estimator -d estimator -c "SELECT id, embedding <=> (SELECT embedding FROM budget_chunks ORDER BY id LIMIT 1) AS distance FROM budget_chunks ORDER BY distance LIMIT 3;"
```

Qué datastore toca cada camino:

| Camino | Redis | pgvector |
|---|---|---|
| Formulario (`/api/v1/estimate/stream`) | cachés exacta y semántica | no |
| `POST /api/v1/estimate` (bloqueante) | no (a propósito) | no |
| Modo multi-agente y endpoints RAG (`/search`, `/v1/...`) | overrides, idempotencia | sí |

### 5. Reinicio sin pasos manuales

```powershell
docker compose down
```

```powershell
docker compose up -d
```

Esperado: todo vuelve a `(healthy)` sin más pasos y el corpus sigue ahí:

```powershell
docker compose exec postgres psql -U estimator -d estimator -c "SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM budget_chunks) AS budget_chunks;"
```

> **Nunca uses `docker compose down -v`** (ni `docker volume rm`): borra `lidr-postgres-data`,
> `lidr-redis-data` y `lidr-hf-cache`, y con ellos el corpus cuyos embeddings ya se pagaron.

## Modo desarrollo

`docker-compose.dev.yml` es una comodidad local, no el entregable: publica `8000` (Swagger en
http://localhost:8000/docs), `5432` (tests de integración) y `6379` (RedisInsight), monta el código y
recarga al guardar.

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

Para volver al modo estricto: `docker compose up -d` (recrea los contenedores sin los puertos).

Sin Docker para el código (solo infraestructura publicada):

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d postgres redis
```

```powershell
cd ai-service; uv run uvicorn app.main:app --reload
```

`ai-service` lee el `.env` de la raíz. El frontend solo lee variables de entorno, así que hay que
cargárselas (`--env-file`), con `AI_SERVICE_URL` apuntando a `localhost`:

```powershell
cd frontend; $env:AI_SERVICE_URL="http://localhost:8000"; uv run --env-file ../.env --with-requirements requirements.txt streamlit run streamlit_app.py
```

## Las dos capas de autenticación

| Capa | Cabecera | Qué demuestra | Qué cubre |
|---|---|---|---|
| Entre servicios | `X-Service-Token` (`AI_SERVICE_TOKEN`) | Quien llama es otro servicio del despliegue | Toda la API salvo `/health`, `/docs`, `/redoc`, `/openapi.json` y `OPTIONS` |
| Por router | `X-API-Key` (`RETRIEVAL_API_KEY`, `ESTIMATE_API_KEY`) | Quien llama puede usar ese router | `/v1/retrieval/*` y `/v1/estimate/*` |

Son independientes: el token no sustituye a la API key (un router protegido exige ambas) y la API key
no sustituye al token. Sin token o con uno incorrecto: `401` con
`{"detail": {"reason": "invalid_service_token", ...}}` y el evento `service_token_rejected` en el log
(nunca el valor). Con `AI_SERVICE_TOKEN` vacío el control queda desactivado y se registra
`service_token_disabled` al arrancar.

## Qué falta para producción

- **Secretos** en un gestor (Docker/Kubernetes secrets, Vault, Key Vault), no en `.env`; rotación del
  token y de las claves. Credenciales de Postgres distintas de `estimator` y contraseña en Redis.
- **TLS** delante del frontend (proxy inverso) y, si la red no es de confianza, entre servicios.
- **Autenticación de usuarios** en la UI: hoy cualquiera que llegue al puerto 8501 puede estimar.
- **CORS** y cabeceras de seguridad si algún cliente de navegador llega a llamar a la API.
- **Réplicas**: las sesiones conversacionales están en memoria de `ai-service`, así que habría que
  externalizarlas; las migraciones pasarían a un job aparte (`RUN_MIGRATIONS=false` en las réplicas).
- **Imágenes fijadas** por versión o digest (`redis-stack-server:latest`), copias de seguridad de los
  volúmenes, límites de recursos y observabilidad centralizada.
