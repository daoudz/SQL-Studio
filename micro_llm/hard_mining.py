"""Opt-in, Local-Only Hard-Example Mining Logger & Failure-Class Dashboard (Phase 2 / Prompt 12).

Zero PyTorch, zero network calls, Pyodide-safe (stdlib only).
Disabled by default: nothing is written to disk unless callers explicitly pass a local ``log_path``.
Logs four event types:
  - ``abstention``
  - ``repair``
  - ``validator_rejection``
  - ``user_correction``

Tracks five canonical failure classes over time (weekly & daily buckets):
  ``date``, ``join``, ``analytic``, ``schema-link``, ``dialect``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

FAILURE_CLASSES: tuple[str, ...] = ("date", "join", "analytic", "schema-link", "dialect")
EVENT_TYPES: tuple[str, ...] = ("abstention", "repair", "validator_rejection", "user_correction")

_ANALYTIC_RE = re.compile(
    r"\b(?:OVER\s*\(|ROW_NUMBER|QUALIFY|RANK|DENSE_RANK|NTILE|LAG|LEAD|FIRST_VALUE|LAST_VALUE|"
    r"CONNECT\s+BY|PIVOT|UNPIVOT|ROLLUP|CUBE|GROUPING\s+SETS|RUNNING\s+TOTAL|TOP\s+\d+\s+PER)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:DATE_FORMAT|STR_TO_DATE|STRFTIME|TO_DATE|TO_CHAR|TRUNC|EXTRACT|DATEADD|DATEDIFF|"
    r"TD_MONTH_BEGIN|TD_MONTH_END|EOMONTH|CURDATE|SYSDATE|CURRENT_DATE|BETWEEN)\b|"
    r"\b(?:19|20)\d{2}--?\d{0,2}-?\d{0,2}\b|\b(?:monthly|by\s+month|per\s+month|after\s+(?:19|20)\d{2}|"
    r"before\s+(?:19|20)\d{2}|hired\s+(?:after|before|in))\b",
    re.IGNORECASE,
)
_JOIN_RE = re.compile(r"\b(?:INNER\s+|LEFT\s+|RIGHT\s+|FULL\s+|CROSS\s+|OUTER\s+)?JOIN\b", re.IGNORECASE)


def empty_failure_class_counts() -> dict[str, int]:
    """Return zero-initialized dict with all 5 canonical failure classes."""
    return {cls: 0 for cls in FAILURE_CLASSES}


def classify_failure_classes(
    *,
    question: str = "",
    sql: str = "",
    dialect: str = "",
    validator_codes: tuple[str, ...] | list[str] = (),
    abstain_reason: str | None = None,
    repair_log: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    exec_error: str | None = None,
    schema_tables: dict[str, list[str]] | None = None,
) -> list[str]:
    """Classify a failure/repair/correction event into canonical FAILURE_CLASSES."""
    matched: set[str] = set()

    # 1. Validator codes
    all_codes: list[str] = [str(c).upper() for c in validator_codes if c]
    for entry in repair_log or ():
        if isinstance(entry, dict):
            for c in entry.get("codes", ()) or ():
                if c:
                    all_codes.append(str(c).upper())
            if entry.get("code"):
                all_codes.append(str(entry["code"]).upper())

    for code in all_codes:
        if code.startswith("DAT"):
            matched.add("date")
        elif code.startswith("DIA_"):
            matched.add("dialect")
        elif code.startswith("SCH"):
            matched.add("schema-link")
        elif code == "SYN015":
            matched.add("join")

    # 2. Abstain reasons
    ar = (abstain_reason or "").lower()
    if any(k in ar for k in ("ambiguous_table", "no_schema_match", "unknown_table", "schema", "ambiguous")):
        matched.add("schema-link")
    if "date" in ar:
        matched.add("date")

    # 3. SQLite / DB execution error strings
    err = (exec_error or "").lower()
    if any(k in err for k in ("no such column", "no_such_column", "no such table", "no_such_table", "ambiguous column", "ambiguous_column")):
        matched.add("schema-link")
    if any(k in err for k in ("no such function", "no_such_function")):
        matched.add("dialect")

    # 4. SQL & question structure
    combined = f"{sql or ''} {question or ''}"
    if _ANALYTIC_RE.search(combined):
        matched.add("analytic")
    if _JOIN_RE.search(sql or ""):
        matched.add("join")
    elif schema_tables and len(schema_tables) >= 2:
        ql = (question or "").lower()
        tbl_hits = sum(
            1
            for tbl in schema_tables
            if tbl.split(".")[-1].lower().rstrip("s") in ql
        )
        if tbl_hits >= 2:
            matched.add("join")
    if _DATE_RE.search(combined):
        matched.add("date")

    return [cls for cls in FAILURE_CLASSES if cls in matched]


def infer_complexity_tag(
    *,
    question: str = "",
    sql: str = "",
    failure_classes: tuple[str, ...] | list[str] = (),
) -> str:
    """Infer Prompt-8 complexity bucket ('analytic' | 'date' | 'join' | 'basic')."""
    fset = set(failure_classes)
    combined = f"{sql or ''} {question or ''}"
    if "analytic" in fset or _ANALYTIC_RE.search(combined):
        return "analytic"
    if "date" in fset or _DATE_RE.search(combined):
        return "date"
    if "join" in fset or _JOIN_RE.search(sql or ""):
        return "join"
    return "basic"


def _parse_utc_timestamp(ts: str | None) -> datetime.datetime:
    if not ts:
        return datetime.datetime.now(datetime.timezone.utc)
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _buckets_for_dt(dt: datetime.datetime) -> tuple[str, str]:
    iso_y, iso_w, _ = dt.isocalendar()
    return f"{iso_y}-W{iso_w:02d}", dt.strftime("%Y-%m-%d")


class HardExampleLogger:
    """Opt-in local JSONL logger for abstentions, repairs, validator rejections, and user corrections."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path: Path | None = Path(log_path) if log_path is not None else None

    @property
    def enabled(self) -> bool:
        return self.log_path is not None

    def log_event(
        self,
        event_type: str,
        *,
        dialect: str,
        question: str = "",
        schema_tables: dict[str, list[str]] | None = None,
        failed_sql: str = "",
        corrected_sql: str | None = None,
        validator_codes: tuple[str, ...] | list[str] = (),
        abstain_reason: str | None = None,
        repair_log: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        exec_error: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any] | None:
        """Append a single local failure/correction event when opted in; no-op when disabled."""
        if not self.enabled or self.log_path is None:
            return None
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unsupported event_type {event_type!r}; expected one of {EVENT_TYPES}.")

        dt = _parse_utc_timestamp(timestamp_utc)
        week_bucket, day_bucket = _buckets_for_dt(dt)
        codes_list = [str(c) for c in validator_codes if c]
        f_classes = classify_failure_classes(
            question=question,
            sql=f"{failed_sql or ''} {corrected_sql or ''}".strip(),
            dialect=dialect,
            validator_codes=codes_list,
            abstain_reason=abstain_reason,
            repair_log=repair_log,
            exec_error=exec_error,
            schema_tables=schema_tables,
        )
        complexity = infer_complexity_tag(
            question=question,
            sql=corrected_sql or failed_sql,
            failure_classes=f_classes,
        )
        ts_iso = dt.isoformat()
        digest_src = json.dumps(
            {
                "event_type": event_type,
                "ts": ts_iso,
                "dialect": dialect,
                "question": question,
                "failed_sql": failed_sql,
                "corrected_sql": corrected_sql,
            },
            sort_keys=True,
        )
        event_id = "hm_" + hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]

        record: dict[str, Any] = {
            "event_id": event_id,
            "timestamp_utc": ts_iso,
            "week_bucket": week_bucket,
            "day_bucket": day_bucket,
            "event_type": event_type,
            "dialect": str(dialect or "").lower().strip(),
            "question": question,
            "schema_tables": schema_tables or {},
            "failed_sql": failed_sql,
            "corrected_sql": corrected_sql,
            "validator_codes": codes_list,
            "abstain_reason": abstain_reason,
            "repair_log": list(repair_log or []),
            "exec_error": exec_error,
            "failure_classes": f_classes,
            "complexity": complexity,
            "metadata": dict(metadata or {}),
        }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        return record

    def log_abstention(
        self,
        *,
        dialect: str,
        question: str,
        schema_tables: dict[str, list[str]] | None,
        abstain_reason: str | None,
        failed_sql: str = "",
        validator_codes: tuple[str, ...] | list[str] = (),
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any] | None:
        return self.log_event(
            "abstention",
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            validator_codes=validator_codes,
            abstain_reason=abstain_reason,
            metadata=metadata,
            timestamp_utc=timestamp_utc,
        )

    def log_repair(
        self,
        *,
        dialect: str,
        question: str,
        schema_tables: dict[str, list[str]] | None,
        failed_sql: str,
        corrected_sql: str | None,
        repair_log: list[dict[str, Any]],
        validator_codes: tuple[str, ...] | list[str] = (),
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any] | None:
        return self.log_event(
            "repair",
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            corrected_sql=corrected_sql,
            repair_log=repair_log,
            validator_codes=validator_codes,
            metadata=metadata,
            timestamp_utc=timestamp_utc,
        )

    def log_validator_rejection(
        self,
        *,
        dialect: str,
        question: str = "",
        schema_tables: dict[str, list[str]] | None = None,
        failed_sql: str = "",
        validator_codes: tuple[str, ...] | list[str] = (),
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any] | None:
        return self.log_event(
            "validator_rejection",
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            validator_codes=validator_codes,
            metadata=metadata,
            timestamp_utc=timestamp_utc,
        )

    def log_user_correction(
        self,
        *,
        dialect: str,
        question: str,
        schema_tables: dict[str, list[str]] | None,
        failed_sql: str,
        corrected_sql: str,
        validator_codes: tuple[str, ...] | list[str] = (),
        metadata: dict[str, Any] | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any] | None:
        return self.log_event(
            "user_correction",
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            corrected_sql=corrected_sql,
            validator_codes=validator_codes,
            metadata=metadata,
            timestamp_utc=timestamp_utc,
        )


def load_events(
    log_path: str | Path,
    *,
    since_days: int | None = None,
    now_utc: datetime.datetime | None = None,
) -> list[dict[str, Any]]:
    """Load hard-mining JSONL events from a local file, optionally filtered to recent ``since_days``."""
    p = Path(log_path)
    if not p.is_file():
        return []
    cutoff: datetime.datetime | None = None
    if since_days is not None:
        ref = now_utc or datetime.datetime.now(datetime.timezone.utc)
        cutoff = ref - datetime.timedelta(days=since_days)

    events: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if cutoff is not None:
                dt = _parse_utc_timestamp(ev.get("timestamp_utc"))
                if dt < cutoff:
                    continue
            events.append(ev)
    return events


def build_failure_dashboard(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate failure class counts overall and over time (weekly & daily buckets)."""
    class_counts = empty_failure_class_counts()
    by_event_type: Counter[str] = Counter()
    by_dialect: Counter[str] = Counter()
    by_complexity: Counter[str] = Counter()
    by_week: dict[str, dict[str, Any]] = {}
    by_day: dict[str, dict[str, Any]] = {}

    for ev in events:
        ev_type = str(ev.get("event_type") or "unknown")
        dialect = str(ev.get("dialect") or "unknown").lower()
        complexity = str(ev.get("complexity") or "basic")
        by_event_type[ev_type] += 1
        by_dialect[dialect] += 1
        by_complexity[complexity] += 1

        f_classes = ev.get("failure_classes")
        if f_classes is None:
            f_classes = classify_failure_classes(
                question=str(ev.get("question") or ""),
                sql=f"{ev.get('failed_sql') or ''} {ev.get('corrected_sql') or ''}".strip(),
                dialect=dialect,
                validator_codes=ev.get("validator_codes") or (),
                abstain_reason=ev.get("abstain_reason"),
                repair_log=ev.get("repair_log") or (),
                exec_error=ev.get("exec_error"),
                schema_tables=ev.get("schema_tables"),
            )

        dt = _parse_utc_timestamp(ev.get("timestamp_utc"))
        week_b = str(ev.get("week_bucket") or _buckets_for_dt(dt)[0])
        day_b = str(ev.get("day_bucket") or _buckets_for_dt(dt)[1])

        wk = by_week.setdefault(week_b, {"total": 0, "class_counts": empty_failure_class_counts()})
        wk["total"] += 1
        dy = by_day.setdefault(day_b, {"total": 0, "class_counts": empty_failure_class_counts()})
        dy["total"] += 1

        for cls in f_classes:
            if cls in class_counts:
                class_counts[cls] += 1
                wk["class_counts"][cls] += 1
                dy["class_counts"][cls] += 1

    return {
        "total_events": len(events),
        "class_counts": class_counts,
        "by_event_type": dict(sorted(by_event_type.items())),
        "by_dialect": dict(sorted(by_dialect.items())),
        "by_complexity": dict(sorted(by_complexity.items())),
        "timeline_by_week": dict(sorted(by_week.items())),
        "timeline_by_day": dict(sorted(by_day.items())),
    }


def format_failure_dashboard_markdown(dashboard: dict[str, Any]) -> str:
    """Render a concise Markdown summary of failure classes over time."""
    lines = [
        "# Hard-Example Mining — Failure Class Dashboard",
        "",
        f"Total logged events: **{dashboard.get('total_events', 0)}**",
        "",
        "## Overall Failure Classes",
        "",
        "| Failure Class | Count |",
        "|---|---:|",
    ]
    counts = dashboard.get("class_counts") or empty_failure_class_counts()
    for cls in FAILURE_CLASSES:
        lines.append(f"| `{cls}` | {counts.get(cls, 0)} |")

    timeline = dashboard.get("timeline_by_week") or {}
    if timeline:
        header_cols = " | ".join(f"`{cls}`" for cls in FAILURE_CLASSES)
        sep_cols = " | ".join("---:" for _ in FAILURE_CLASSES)
        lines.extend(
            [
                "",
                "## Weekly Trend",
                "",
                f"| Week | Total | {header_cols} |",
                f"|---|---:|{sep_cols}|",
            ]
        )
        for wk, payload in timeline.items():
            cc = payload.get("class_counts") or {}
            vals = " | ".join(str(cc.get(cls, 0)) for cls in FAILURE_CLASSES)
            lines.append(f"| {wk} | {payload.get('total', 0)} | {vals} |")

    return "\n".join(lines) + "\n"
