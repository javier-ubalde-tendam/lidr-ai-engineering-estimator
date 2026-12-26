"""Sesión 16: dashboard de latencia, coste y tasa de error a partir de los logs estructurados.

    uv run python eval/dashboard.py                          # lanza él `docker compose logs`
    uv run python eval/dashboard.py --since 1h               # solo la última hora
    uv run python eval/dashboard.py --log-file ai.log        # o lee un fichero ("-" = stdin)

Solo usa la librería estándar. Lee el evento ``request_completed`` (uno por petición, emitido
por el middleware de ``app/main.py``); necesita LOG_FORMAT=json.
"""

import argparse
import codecs
import html
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

EVENT = "request_completed"
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_HTML = EVAL_DIR / "reports" / "dashboard.html"


def decode_log(data: bytes) -> str:
    # PowerShell 5.1 escribe UTF-16 con BOM al redirigir con ">"; el resto suele ser UTF-8
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def parse_events(text: str) -> list[dict[str, Any]]:
    """Se queda con las líneas JSON de nuestro evento e ignora todo lo demás."""
    events = []
    for line in text.splitlines():
        brace = line.find("{")  # salta el prefijo "ai-service-1  | " de docker compose
        if brace == -1 or EVENT not in line:
            continue
        try:
            record = json.loads(line[brace:])
        except json.JSONDecodeError:
            continue
        if record.get("event") == EVENT:
            events.append(record)
    return events


def percentile(values: list[float], pct: int) -> float:
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1] if ordered else 0.0


def summarise(events: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(events)
    latencies = [e.get("latency_ms", 0) for e in events]
    cost = sum(e.get("cost_usd", 0.0) for e in events)
    errors = sum(1 for e in events if not 200 <= e.get("status", 0) < 300)
    return {
        "requests": count,
        "errors": errors,
        "error_rate": errors / count if count else 0.0,
        "latency_mean_ms": sum(latencies) / count if count else 0.0,
        "latency_p95_ms": percentile(latencies, 95),
        "cost_total_usd": cost,
        "cost_per_request_usd": cost / count if count else 0.0,
        "prompt_tokens": sum(e.get("prompt_tokens", 0) for e in events),
        "completion_tokens": sum(e.get("completion_tokens", 0) for e in events),
    }


def aggregate(events: list[dict[str, Any]]) -> dict[str, Any]:
    paths: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        paths.setdefault(event.get("path", "?"), []).append(event)
    rows = {path: summarise(group) for path, group in paths.items()}
    return {
        "overall": summarise(events),
        # Primero los endpoints que más gastan
        "by_path": dict(sorted(rows.items(), key=lambda item: -item[1]["cost_total_usd"])),
    }


HEADERS = [
    "Endpoint",
    "Peticiones",
    "Errores (no 2xx)",
    "Latencia media",
    "Latencia p95",
    "Coste/petición",
    "Coste total",
    "Tokens entrada / salida",
]


def _cells(name: str, row: dict[str, Any]) -> list[str]:
    return [
        name,
        str(row["requests"]),
        f"{row['errors']} ({row['error_rate']:.0%})",
        f"{row['latency_mean_ms'] / 1000:.2f} s",
        f"{row['latency_p95_ms'] / 1000:.2f} s",
        f"${row['cost_per_request_usd']:.4f}",
        f"${row['cost_total_usd']:.4f}",
        f"{row['prompt_tokens']:,} / {row['completion_tokens']:,}",
    ]


def render_terminal(report: dict[str, Any]) -> str:
    table = [HEADERS] + [_cells(path, row) for path, row in report["by_path"].items()]
    table.append(_cells("TOTAL", report["overall"]))
    widths = [max(len(row[i]) for row in table) for i in range(len(HEADERS))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        for row in table
    )


def render_html(report: dict[str, Any]) -> str:
    total = report["overall"]
    cards = [
        ("Peticiones", str(total["requests"])),
        ("Tasa de error", f"{total['error_rate']:.1%}"),
        ("Latencia media", f"{total['latency_mean_ms'] / 1000:.2f} s"),
        ("Latencia p95", f"{total['latency_p95_ms'] / 1000:.2f} s"),
        ("Coste por petición", f"${total['cost_per_request_usd']:.4f}"),
        ("Coste total", f"${total['cost_total_usd']:.4f}"),
    ]
    card_html = "".join(f"<div class=card><small>{k}</small><b>{v}</b></div>" for k, v in cards)
    peak = max((r["latency_p95_ms"] for r in report["by_path"].values()), default=0) or 1
    head = "".join(f"<th>{title}</th>" for title in [*HEADERS, "p95 relativa"])
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(cell)}</td>" for cell in _cells(path, row))
        + f'<td><div class=bar style="width:{row["latency_p95_ms"] / peak * 120:.0f}px"></div></td>'
        + "</tr>"
        for path, row in report["by_path"].items()
    )
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Servicio IA - monitorización</title>
<style>
 body {{ font: 14px "Segoe UI", sans-serif; margin: 24px; color: #222; }}
 .cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }}
 .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 12px 16px; }}
 .card small {{ display: block; color: #666; }} .card b {{ font-size: 24px; }}
 table {{ border-collapse: collapse; }}
 th, td {{ border-bottom: 1px solid #ddd; padding: 6px 10px; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; font-family: Consolas, monospace; }}
 .bar {{ height: 10px; background: #c2660c; }}
</style></head><body>
<h1>Servicio IA - monitorización</h1>
<p>Generado el {datetime.now().astimezone():%Y-%m-%d %H:%M} a partir de los eventos <code>{EVENT}</code>
(/health excluido).</p>
<div class=cards>{card_html}</div>
<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>
</body></html>"""


def read_logs(log_file: str | None, since: str | None = None) -> str:
    if log_file == "-":
        return decode_log(sys.stdin.buffer.read())
    if log_file:
        return decode_log(Path(log_file).read_bytes())
    # Se capturan los bytes directamente: así no interviene la codificación de PowerShell
    command = ["docker", "compose", "logs", "--no-log-prefix", "ai-service"]
    if since:
        command[3:3] = ["--since", since]  # p. ej. "1h" o "2026-12-26T11:02:00Z"
    done = subprocess.run(command, cwd=EVAL_DIR.parent.parent, capture_output=True, check=True)
    return decode_log(done.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dashboard a partir de los logs del servicio IA.")
    parser.add_argument("--log-file", help='fichero de logs ("-" = stdin); sin él usa docker')
    parser.add_argument("--since", help="solo logs de docker desde entonces (1h, fecha ISO)")
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML, help="HTML de salida")
    args = parser.parse_args(argv)

    events = parse_events(read_logs(args.log_file, args.since))
    if not events:
        print(f"No hay eventos {EVENT}. Revisa LOG_FORMAT=json y que haya habido tráfico.")
        return 1
    report = aggregate(events)
    print(render_terminal(report))
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(render_html(report), encoding="utf-8")
    print(f"\nHTML: {args.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
