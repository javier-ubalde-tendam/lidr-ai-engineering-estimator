"""Run the Session 14 multi-agent flow (supervisor + human review) and print a readable report.

    # Offline parcial: MemorySaver + canned retrieval (the LLM calls are real: needs OPENAI_API_KEY)
    uv run python scripts/run_supervisor_s14.py --memory --stub --decision approve

    # See a [DENIED] row in the audit trail (a forbidden tool call is injected by this script only)
    uv run python scripts/run_supervisor_s14.py --memory --stub --violate

    # Real run inside Docker (Postgres checkpointer, ingested corpus)
    docker compose exec ai_service python scripts/run_supervisor_s14.py \\
        --out exercises/session-14/example_run_edge_case.txt

The script runs START, prints the pause (reasons and confidence) when the human gate trips, resumes
it with ``--decision`` and prints ROUTING TRACE, AUDIT TRAIL, HUMAN REVIEW, the final estimate, the
status and the ``thread_id`` (``s14:<estimation_id>``, the same namespace the HTTP API uses). With
``LOGFIRE_TOKEN`` in ``.env`` both legs (start and resume) are exported inside ONE root span.
Exit code: 0 when the graph finishes, 1 when it raises.
"""

import argparse
import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Reuse the stub loader of the S12 script (scripts/ is sys.path[0] when this file is run)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import logfire
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from run_agent_s12 import load_stub_search, make_stub_backend

from app.api.graph_runtime import build_graph_dependencies
from app.config import get_settings
from app.domain.graph import GraphDependencies
from app.domain.graph.supervisor import build_supervisor_graph, guarded_dispatch
from app.foundation.observability import configure_logfire
from app.foundation.persistence.checkpointer import open_checkpointer

DEFAULT_TRANSCRIPT = ROOT / "exercises" / "session-14" / "sample_transcript_edge_case.txt"
THREAD_PREFIX = "s14"
OUTCOME_TAG = {"ok": "OK", "denied": "DENIED", "error": "ERROR"}


def routing_trace(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["ROUTING TRACE"]
    lines += [
        f"  step {r['step']}: -> {r['next_agent']:<22} [{r['source']}] {r['reason']}" for r in rows
    ]
    return lines


def audit_trail(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["AUDIT TRAIL"]
    for row in rows:
        duration = f"{row['duration_ms']} ms" if row.get("duration_ms") is not None else "-"
        lines.append(
            f"  [{OUTCOME_TAG.get(row['outcome'], row['outcome'].upper())}] step {row['step']} "
            f"{row['agent']:<22} {row['action']:<28} digest={row.get('args_digest') or '-':<12} "
            f"{duration:>8}  {row['summary']}"
        )
    return lines


def estimate_lines(estimate: dict[str, Any] | None) -> list[str]:
    if not estimate:
        return ["  (none)"]
    lines = [
        f"  - {c['name']}: {c['hours']:g} h  refs={', '.join(c['reference_budget_ids']) or '-'}"
        for c in estimate["components"]
    ]
    return [*lines, f"  TOTAL: {estimate['total_hours']:g} h", f"  NOTES: {estimate['notes']}"]


def human_review(pause: dict[str, Any] | None, final: dict[str, Any]) -> list[str]:
    lines = ["HUMAN REVIEW"]
    if pause is None:
        return [*lines, "  (the gate did not trip: no human review was needed)"]
    lines.append(f"  confidence {pause['confidence']} vs threshold {pause['threshold']}")
    lines += [f"  reason: {reason}" for reason in pause["reasons"]]
    lines.append("  system proposal (engineer-hours):")
    lines += [f"  {line}" for line in estimate_lines(pause["estimate"])]
    decision = final.get("human_decision") or {}
    lines.append(
        f"  human decision: {decision.get('decision')}  note: {decision.get('note') or '-'}"
    )
    return lines


def format_report(estimation_id: str, pause: dict[str, Any] | None, final: dict[str, Any]) -> str:
    lines = [f"ESTIMATION {estimation_id}", "", "REQUIREMENTS"]
    lines += [f"  - {requirement}" for requirement in final.get("requirements", [])]
    lines += ["", "COMPONENTS"]
    lines += [f"  - {c['name']} [{c['category']}]" for c in final.get("components", [])]
    lines += ["", *routing_trace(final.get("routing_history", []))]
    lines += ["", *audit_trail(final.get("agent_contributions", []))]
    lines += ["", *human_review(pause, final)]
    lines += ["", "FINAL ESTIMATE (engineer-hours)", *estimate_lines(final.get("estimate"))]
    lines += ["", f"STATUS: {final.get('status')}", "", "ERRORS"]
    lines += [f"  - {error}" for error in final.get("errors", [])] or ["  (none)"]
    return "\n".join(lines)


@asynccontextmanager
async def _checkpointer(memory: bool) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    if memory:
        yield MemorySaver()
    else:
        async with open_checkpointer() as saver:
            yield saver


def _dependencies(stub: bool) -> GraphDependencies:
    deps = build_graph_dependencies()
    if not stub:
        return deps
    # Same models and wrapper, canned retrieval (no database)
    return GraphDependencies(
        llm_wrapper=deps.llm_wrapper,
        search_backend=make_stub_backend(load_stub_search()),
        settings=deps.settings,
    )


def _resume_payload(decision: str, note: str | None, estimate: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"decision": decision}
    if note:
        payload["note"] = note
    if decision == "adjust":
        # Demonstration adjustment: the reviewer raises every component by 10 %
        payload["estimate_overrides"] = {
            "components": [
                {"name": c["name"], "hours": round(c["hours"] * 1.1, 1)}
                for c in estimate["components"]
            ]
        }
    return payload


async def _violation_row(estimation_id: str, deps: GraphDependencies) -> dict[str, Any]:
    """A forbidden call (the searcher asks for ``calculate_estimate``): denied, never executed."""
    from app.generation.agentic.agent_tools import build_tool_registry

    _, row = await guarded_dispatch(
        "budget_searcher",
        "calculate_estimate",
        {"components": []},
        step=0,
        estimation_id=estimation_id,
        registry=build_tool_registry(deps.search_backend),
    )
    return dict(row)


async def run(
    transcript: str,
    estimation_id: str,
    *,
    memory: bool,
    stub: bool,
    decision: str,
    note: str | None,
    violate: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    deps = _dependencies(stub)
    async with _checkpointer(memory) as checkpointer:
        graph = build_supervisor_graph(checkpointer, deps)
        config: Any = {"configurable": {"thread_id": f"{THREAD_PREFIX}:{estimation_id}"}}
        initial: dict[str, Any] = {"transcript": transcript, "estimation_id": estimation_id}
        if violate:
            initial["agent_contributions"] = [await _violation_row(estimation_id, deps)]
        # One root span so the start leg and the resume leg land in the same Logfire trace
        with logfire.span("supervisor_s14_run", estimation_id=estimation_id):
            await graph.ainvoke(initial, config)
            snapshot = await graph.aget_state(config)
            pause: dict[str, Any] | None = None
            if snapshot.next:
                pause = snapshot.interrupts[0].value
                print(f"PAUSED at '{snapshot.next[0]}' (human review): {pause['reasons']}")
                print(f"  confidence {pause['confidence']} vs threshold {pause['threshold']}")
                print(f"Resuming with decision '{decision}'...\n")
                payload = _resume_payload(decision, note, pause["estimate"])
                await graph.ainvoke(Command(resume=payload), config)
                snapshot = await graph.aget_state(config)
            return pause, dict(snapshot.values)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Session 14 supervisor graph.")
    parser.add_argument("transcript", type=Path, nargs="?", default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--estimation-id", help="Estimation id (default: a new uuid).")
    parser.add_argument("--memory", action="store_true", help="MemorySaver instead of Postgres.")
    parser.add_argument("--stub", action="store_true", help="Offline retrieval (S12 stub).")
    parser.add_argument(
        "--decision", choices=["approve", "adjust", "reject"], default="approve",
        help="Human decision used to resume a paused run.",
    )  # fmt: skip
    parser.add_argument("--note", help="Note attached to the human decision.")
    parser.add_argument(
        "--violate", action="store_true", help="Inject one forbidden tool call to show [DENIED]."
    )
    parser.add_argument("--out", type=Path, help="Also write the report to this file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Transcripts are Spanish/UTF-8: the Windows console default (cp1252) would choke
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    transcript = args.transcript.read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())

    configure_logfire()
    # psycopg's async mode cannot run on Windows' default ProactorEventLoop: use the selector loop
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    try:
        pause, final = asyncio.run(
            run(
                transcript,
                estimation_id,
                memory=args.memory,
                stub=args.stub,
                decision=args.decision,
                note=args.note,
                violate=args.violate,
            ),
            loop_factory=loop_factory,
        )
    except Exception as exc:  # noqa: BLE001 - report any failure with a non-zero exit code
        print(f"Graph failed ({type(exc).__name__}): {str(exc)[:300]}", file=sys.stderr)
        return 1

    report = format_report(estimation_id, pause, final)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"\nReport saved to {args.out}")
    print(f"\nthread_id: {THREAD_PREFIX}:{estimation_id}")
    if get_settings().LOGFIRE_TOKEN:
        print("Trace: open Logfire (Live view) and look for the 'supervisor_s14_run' span.")
    else:
        print("No LOGFIRE_TOKEN set: spans were not exported (set it in .env to see the trace).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
