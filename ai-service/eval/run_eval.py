"""Sesión 16: arnés de evaluación contra el servicio EN MARCHA (llama al modelo real y cuesta dinero).

    uv run python eval/run_eval.py                  # golden set completo
    uv run python eval/run_eval.py --limit 1        # prueba barata
    uv run python eval/run_eval.py --case case-006-avionics-abstention

Claves por variable de entorno (AI_SERVICE_TOKEN y ESTIMATE_API_KEY); en el host se toman del
``.env`` de la raíz si no están definidas. La URL es EVAL_BASE_URL o --base-url: no se usa
AI_SERVICE_URL porque ``http://ai-service:8000`` solo resuelve dentro de la red de Docker.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_SET = EVAL_DIR / "golden_set.json"
REPORTS_DIR = EVAL_DIR / "reports"
ROOT_ENV = EVAL_DIR.parent.parent / ".env"  # dentro del contenedor no existe
ENDPOINT = "/v1/estimate/from-transcript"
# El endpoint admite 10/minuto: se deja margen para no comerse un 429 a mitad de una tanda pagada
MAX_CALLS_PER_MINUTE = 8


def load_golden_set(path: Path = GOLDEN_SET) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("hay ids de caso repetidos")
    for case in cases:
        if len(case["transcript"]) < 100:
            raise ValueError(f"{case['id']}: el endpoint exige al menos 100 caracteres")
        if not case.get("expect_abstention"):
            low, high = case["acceptable_range"]
            if not low <= case["expected_engineer_days"] <= high:
                raise ValueError(f"{case['id']}: el valor esperado está fuera de su rango")
    return cases


def build_headers() -> dict[str, str]:
    # La variable de entorno manda; el .env es solo la comodidad de ejecutar desde el host
    values = {**dotenv_values(ROOT_ENV), **os.environ}
    headers = {}
    if values.get("AI_SERVICE_TOKEN"):
        headers["X-Service-Token"] = values["AI_SERVICE_TOKEN"]
    if values.get("ESTIMATE_API_KEY"):
        headers["X-API-Key"] = values["ESTIMATE_API_KEY"]
    return headers


def call_estimate(client: httpx.Client, case: dict[str, Any]) -> dict[str, Any]:
    """Una petición cronometrada. Sin ``idempotency_key``: devolvería una respuesta guardada."""
    started = time.perf_counter()
    status, body, request_id, error = 0, {}, None, None
    try:
        response = client.post(ENDPOINT, json={"transcript": case["transcript"]})
        status = response.status_code
        request_id = response.headers.get("X-Request-ID")
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:  # timeout, conexión o cuerpo que no es JSON
        error = f"{type(exc).__name__}: {exc}"
    return {
        "status": status,
        "body": body,
        "request_id": request_id,
        "error": error,
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


def evaluate_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    abstention = bool(case.get("expect_abstention"))
    evaluation: dict[str, Any] = {
        "id": case["id"],
        "type": "abstention" if abstention else "estimation",
        "status": result["status"],
        "latency_ms": round(result["latency_ms"]),
        "request_id": result.get("request_id"),
        "passed": False,
        "predicted": None,
        "confidence": None,
    }
    if result["status"] != 200 or result.get("error"):
        # Un error cuenta como fallo del caso; la tanda continúa
        evaluation["error"] = result.get("error") or str(result["body"])[:300]
        return evaluation

    body = result["body"]
    predicted = body.get("total_engineer_days")
    evaluation["predicted"] = predicted
    evaluation["confidence"] = body.get("confidence")

    if abstention:
        evaluation["passed"] = body.get("confidence") == "insufficient" and predicted is None
        return evaluation

    low, high = case["acceptable_range"]
    tasks = [task for module in body.get("modules") or [] for task in module.get("tasks") or []]
    cited = sorted({s["document_id"] for task in tasks for s in task.get("sources") or []})
    expected_sources = case.get("expected_sources_include") or []
    evaluation.update(
        passed=predicted is not None and low <= predicted <= high,
        expected=case["expected_engineer_days"],
        acceptable_range=[low, high],
        abs_error=None if predicted is None else abs(predicted - case["expected_engineer_days"]),
        grounded_tasks=sum(1 for task in tasks if task.get("grounded")),
        total_tasks=len(tasks),
        cited_budgets=cited,
        # Informativo (no decide el aprobado): ¿citó algún presupuesto de los que esperábamos?
        expected_source_hit=bool(set(cited) & set(expected_sources)) if expected_sources else None,
    )
    return evaluation


def percentile(values: list[float], pct: int) -> float | None:
    """Percentil "nearest rank": el valor que deja por debajo al menos el ``pct`` % de la lista."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def summarise(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    estimations = [e for e in evaluations if e["type"] == "estimation"]
    abstentions = [e for e in evaluations if e["type"] == "abstention"]
    errors = [e["abs_error"] for e in estimations if e.get("abs_error") is not None]
    latencies = [e["latency_ms"] for e in evaluations]
    return {
        "within_range_rate": (
            sum(e["passed"] for e in estimations) / len(estimations) if estimations else None
        ),
        # Solo sobre los casos que devolvieron cifra
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        "abstention_correct": all(e["passed"] for e in abstentions) if abstentions else None,
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95),
        "cases_passed": sum(e["passed"] for e in evaluations),
        "cases_total": len(evaluations),
    }


def fetch_models(client: httpx.Client) -> dict[str, str] | None:
    """Modelos efectivos del servicio (incluye los cambios en caliente), para el informe."""
    try:
        response = client.get("/api/v1/config/models")
        response.raise_for_status()
        return {name: knob["effective"] for name, knob in response.json()["models"].items()}
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        print(f"Aviso: no se pudieron leer los modelos ({type(exc).__name__})")
        return None


def run(cases: list[dict[str, Any]], client: httpx.Client) -> dict[str, Any]:
    started_at = datetime.now().astimezone()
    models = fetch_models(client)
    evaluations: list[dict[str, Any]] = []
    call_times: list[float] = []
    for index, case in enumerate(cases, start=1):
        if len(call_times) >= MAX_CALLS_PER_MINUTE:
            wait = 60 - (time.monotonic() - call_times[-MAX_CALLS_PER_MINUTE])
            if wait > 0:
                print(f"  límite de peticiones: esperando {wait:.0f}s")
                time.sleep(wait)
        call_times.append(time.monotonic())
        print(f"[{index}/{len(cases)}] {case['id']} ...", flush=True)
        result = call_estimate(client, case)
        evaluation = evaluate_case(case, result)
        evaluations.append({**evaluation, "response": result["body"]})
        print(
            f"  {'PASS' if evaluation['passed'] else 'FAIL'}  status={evaluation['status']} "
            f"predicted={evaluation['predicted']} confidence={evaluation['confidence']} "
            f"expected={evaluation.get('acceptable_range', 'abstención')} "
            f"{evaluation['latency_ms'] / 1000:.1f}s",
            flush=True,
        )
    return {
        "started_at": started_at.isoformat(timespec="seconds"),
        "base_url": str(client.base_url),
        "endpoint": ENDPOINT,
        "models": models,
        "metrics": summarise(evaluations),
        "cases": evaluations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa el golden set contra el servicio IA.")
    parser.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://localhost:8000"))
    parser.add_argument("--limit", type=int, help="solo los N primeros casos")
    parser.add_argument("--case", help="solo el caso con este id")
    # gpt-5 razonando tarda minutos: el timeout por defecto de httpx (5 s) fallaría siempre
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    cases = load_golden_set()
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("No hay casos que ejecutar (revisa --case)", file=sys.stderr)
        return 2

    with httpx.Client(
        base_url=args.base_url, headers=build_headers(), timeout=args.timeout
    ) as client:
        report = run(cases, client)

    print(json.dumps(report["metrics"], indent=2))
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"report-{datetime.now().astimezone():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Informe: {path}")
    # Distinto de cero si algo falla: permite usarlo como puerta de regresión
    return 0 if report["metrics"]["cases_passed"] == report["metrics"]["cases_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
