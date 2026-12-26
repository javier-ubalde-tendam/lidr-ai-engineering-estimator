# Mejora de resultados del golden set: dónde nos quedamos

Estado a 2026-12-26. Pausado a petición del autor: retomar solo cuando lo pida.

## Qué se ha probado

| Versión | Cambio | Casos en rango | Con cifra (de 5) | Evidencias |
|---|---|---|---|---|
| Línea base | ninguno (compresión activa) | 0 de 5 | 0 y 0 | [../session16](../session16/README.md) |
| v2 | `AUGMENTATION_COMPRESS=false` | 0 de 5 | 3 y 1 | [README.md](README.md) |

El caso de abstención pasa en todas. Para poder medir hubo que sustituir `gpt-5` y `gpt-5-mini`
(retirados) por `gpt-6.2-sol` y `gpt-6.1-terra`: ver [../../evaluation.md](../../evaluation.md).

Aprendido:

- La compresión borraba `Module`, `Component` y `Description` de cada tarea (comprobado).
- Sin ella, las cifras (13 a 16 jornadas) siguen por debajo de los rangos (mínimos de 27 y 28 en los
  casos que dieron cifra). El modelo solo suma lo que respaldan sus fuentes.
- La misma entrada puede dar cifra en una ejecución y abstención en otra: ejecutar siempre dos veces.
- Sin probar: que la causa sea la cobertura de la búsqueda (10 fragmentos, una sola consulta).

## Cómo está el entorno

- `.env`: `AUGMENTATION_COMPRESS=false` (en `.env.example` sigue `true`), `RETRIEVAL_TOP_K=10`,
  `RERANKER_ENABLED=false`, `RETRIEVAL_SEARCH_MODE=vector`.
- El arreglo definitivo de la compresión no está decidido ni hay cambios de código para ello.

## Siguientes pasos, de uno en uno

1. **v3:** subir solo `RETRIEVAL_TOP_K` de 10 a 30. Mirar cuántos módulos pedidos quedan cubiertos.
2. Si sigue faltando cobertura, probar por separado el reranker o la búsqueda híbrida. Otra opción, ya
   con cambio de código: una búsqueda por módulo en lugar de una sola para todo el proyecto.
3. Decidir el arreglo de la compresión: dejarla desactivada, o que conserve `Module`, `Component` y
   `Description`, con un test.
4. Definir en el prompt que 1 jornada = 8 horas (en v2 el modelo lo asumió en las respuestas
   revisadas).
5. Ampliar el golden set. No tocar los rangos esperados para que los casos pasen.

## Cómo repetir una medición

1. Guardar los logs (`docker compose logs --no-log-prefix ai-service`): se pierden al recrear.
2. Cambiar la variable en `.env` y recrear:
   `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --force-recreate ai-service`
3. Desde `ai-service/`, dos veces: `uv run python eval/run_eval.py` (cuesta dinero: unos $0,10 a
   $0,13 por ejecución en v2; con más fragmentos puede subir).
4. Para comparar dashboards, añadir un 401, un 422 y un streaming (cambiar su texto, o responde la
   caché).
5. Guardar en `docs/evidence/session16-vN/` los informes, el dashboard (`--since` desde el inicio) y
   un `README.md` con la comparación.

## Aparte, con fecha límite

`gpt-4o-mini` y `gpt-4o` se apagan el **2027-01-14** (reemplazo oficial: `gpt-6-luna`). No basta con
cambiar el nombre: faltan el precio en `MODEL_COSTS`, el camino de streaming (`streaming.py`) y el
filtro de `estimate_agent.py`.
