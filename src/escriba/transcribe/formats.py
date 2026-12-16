from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

CANONICAL_SCHEMA_VERSION = 2
TURN_MERGE_GAP_SECONDS: float = 8.0
DEFAULT_SESSION_SOURCE = "live_call"
_SECONDS_PER_HOUR = 3600


# ---------------------------------------------------------------------------
# Session-export builders (shared by app layer and knowledge adapters)
# ---------------------------------------------------------------------------


def _segment_speaker_label(segment: dict[str, Any]) -> str | None:
    """Resolved speaker label for display/export (custom name or raw)."""
    display = segment.get("speaker_display")
    if display:
        return str(display)
    raw = segment.get("speaker")
    return str(raw) if raw else None


def _segments_to_transcript(segments: list[dict[str, Any]]) -> str:
    """Build transcript text using display speaker names when available."""
    parts: list[str] = []
    for seg in segments:
        text = seg.get("text") or ""
        speaker = _segment_speaker_label(seg)
        if speaker:
            parts.append(f"[{speaker}] {text}")
        else:
            parts.append(text)
    return " ".join(parts)


def format_export_timestamp(seconds: float | int | None) -> str:
    """Format segment start time as HH:MM:SS for export."""
    total = int(seconds or 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_session_export_markdown(
    session: dict[str, Any], segments: list[dict[str, Any]]
) -> str:
    """Build a Markdown export bundle for a session."""
    lines: list[str] = [f"# {session.get('name', 'Session')}", ""]

    metadata: list[str] = []
    if session.get("started_at"):
        metadata.append(f"**Date:** {session['started_at']}")
    duration = session.get("duration_seconds")
    if duration is not None:
        metadata.append(f"**Duration:** {format_export_timestamp(duration)}")
    if metadata:
        lines.extend(metadata)
        lines.append("")

    user_notes = (session.get("user_notes") or "").strip()
    if user_notes:
        lines.extend(["## User Notes", "", user_notes, ""])

    notes_text = (session.get("notes_text") or "").strip()
    if notes_text:
        lines.extend(["## Notes", "", notes_text, ""])

    lines.extend(["## Transcript", ""])
    for seg in segments:
        seg_id = seg.get("id")
        anchor = ""
        if seg_id is not None:
            anchor = f'<a id="seg-{int(seg_id)}"></a>'
        timestamp = format_export_timestamp(seg.get("start_time"))
        text = seg.get("text") or ""
        speaker = _segment_speaker_label(seg)
        if speaker:
            safe_speaker = speaker.replace("*", "\\*")
            lines.append(f"{anchor}[{timestamp}] **{safe_speaker}**: {text}")
        else:
            lines.append(f"{anchor}[{timestamp}] {text}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Canonical Markdown v2 (agent-first contract)
# ---------------------------------------------------------------------------

# Characters YAML forbids unescaped in double-quoted scalars (or treats as line
# breaks) that ``json.dumps`` leaves alone.
_YAML_UNSAFE_CODEPOINTS = frozenset(
    [*range(0x7F, 0xA0), 0x2028, 0x2029, 0xFEFF, *range(0xD800, 0xE000), 0xFFFE, 0xFFFF]
)


def _yaml_quote(value: object) -> str:
    """Render ``value`` as a YAML double-quoted scalar (JSON-compatible escaping)."""
    encoded = json.dumps(str(value), ensure_ascii=False)
    return "".join(
        f"\\u{ord(ch):04x}" if ord(ch) in _YAML_UNSAFE_CODEPOINTS else ch
        for ch in encoded
    )


def _yaml_scalar(value: object) -> str:
    """Render a frontmatter scalar: null, number, or escaped string."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return _yaml_quote(value)


def _single_line(value: object) -> str:
    """Collapse whitespace/newlines so a value is safe inside a Markdown heading."""
    return " ".join(str(value).split())


def format_turn_timestamp(seconds: float | int | None) -> str:
    """Format a turn start as ``MM:SS`` (``H:MM:SS`` past one hour)."""
    total = max(int(seconds or 0), 0)
    hours, remainder = divmod(total, _SECONDS_PER_HOUR)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _segment_gap(previous: dict[str, Any], current: dict[str, Any]) -> float:
    """Silence between two segments; falls back to start-to-start without end."""
    current_start = float(current.get("start_time") or 0.0)
    prev_end = previous.get("end_time")
    reference = prev_end if prev_end is not None else previous.get("start_time")
    return current_start - float(reference or 0.0)


def group_speaker_turns(
    segments: list[dict[str, Any]],
    max_gap_seconds: float = TURN_MERGE_GAP_SECONDS,
) -> list[dict[str, Any]]:
    """Merge consecutive same-speaker segments separated by ``<= max_gap_seconds``.

    Each turn keeps the first segment's ``start_time``, the last segment's
    ``end_time``, the resolved ``speaker`` label, and the joined cleaned text.
    Blank segments are dropped.
    """
    turns: list[dict[str, Any]] = []
    last_segment: dict[str, Any] | None = None
    for seg in segments:
        text = " ".join(str(seg.get("text") or "").split())
        if not text:
            continue
        speaker = _segment_speaker_label(seg)
        end_time = seg.get("end_time")
        if (
            turns
            and last_segment is not None
            and turns[-1]["speaker"] == speaker
            and _segment_gap(last_segment, seg) <= max_gap_seconds
        ):
            turn = turns[-1]
            turn["text"] = f"{turn['text']} {text}"
            if end_time is not None:
                turn["end_time"] = end_time
        else:
            turns.append(
                {
                    "start_time": seg.get("start_time"),
                    "end_time": end_time,
                    "speaker": speaker,
                    "text": text,
                }
            )
        last_segment = seg
    return turns


def speaker_display_map(segments: list[dict[str, Any]]) -> dict[str, str]:
    """Raw speaker key -> display label for every speaker present, sorted by key."""
    mapping: dict[str, str] = {}
    for seg in segments:
        raw = seg.get("speaker")
        if raw and raw not in mapping:
            mapping[str(raw)] = _segment_speaker_label(seg) or str(raw)
    return dict(sorted(mapping.items()))


def _rounded_duration(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(round(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _canonical_frontmatter(
    session: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    source: str,
    calendar_event: str | None,
    attendees: list[str] | None,
) -> list[str]:
    lines = [
        "---",
        f"schema_version: {CANONICAL_SCHEMA_VERSION}",
        f"session_id: {_yaml_scalar(session.get('id'))}",
        f"title: {_yaml_scalar(session.get('name') or 'Session')}",
        f"started_at: {_yaml_scalar(session.get('started_at'))}",
        f"ended_at: {_yaml_scalar(session.get('stopped_at'))}",
        f"duration_seconds: {_yaml_scalar(_rounded_duration(session.get('duration_seconds')))}",
        f"source: {_yaml_scalar(source)}",
        f"model: {_yaml_scalar(session.get('model'))}",
        f"language: {_yaml_scalar(session.get('language'))}",
    ]
    if calendar_event:
        lines.append(f"calendar_event: {_yaml_quote(calendar_event)}")
    if attendees:
        lines.append("attendees:")
        lines.extend(f"  - {_yaml_quote(name)}" for name in attendees)
    speakers = speaker_display_map(segments)
    if speakers:
        lines.append("speakers:")
        lines.extend(
            f"  {_yaml_quote(raw)}: {_yaml_quote(display)}"
            for raw, display in speakers.items()
        )
    else:
        lines.append("speakers: {}")
    if session.get("audio_path"):
        lines.append(f"audio_path: {_yaml_quote(session['audio_path'])}")
    lines.append("---")
    return lines


def _canonical_transcript(segments: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["## Transcript", ""]
    for turn in group_speaker_turns(segments):
        stamp = format_turn_timestamp(turn["start_time"])
        speaker = turn["speaker"]
        heading = f"### {_single_line(speaker)} ({stamp})" if speaker else f"### ({stamp})"
        lines.extend([heading, turn["text"], ""])
    return lines


def build_canonical_markdown(
    session: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    source: str = DEFAULT_SESSION_SOURCE,
    calendar_event: str | None = None,
    attendees: list[str] | None = None,
) -> str:
    """Render the agent-first Markdown v2 contract (YAML frontmatter + turns)."""
    lines = _canonical_frontmatter(
        session,
        segments,
        source=source,
        calendar_event=calendar_event,
        attendees=attendees,
    )
    lines.extend(["", f"# {_single_line(session.get('name') or 'Session')}", ""])
    for heading, key in (("## Scratchpad", "user_notes"), ("## Notes", "notes_text")):
        body = (session.get(key) or "").strip()
        if body:
            lines.extend([heading, "", body, ""])
    lines.extend(_canonical_transcript(segments))
    return "\n".join(lines).rstrip("\n") + "\n"


def build_session_export_txt(
    session: dict[str, Any], segments: list[dict[str, Any]]
) -> str:
    """Build a plain-text export bundle for a session."""
    lines: list[str] = [session.get("name", "Session"), ""]

    if session.get("started_at"):
        lines.append(f"Date: {session['started_at']}")
    duration = session.get("duration_seconds")
    if duration is not None:
        lines.append(f"Duration: {format_export_timestamp(duration)}")
    if session.get("started_at") or duration is not None:
        lines.append("")

    user_notes = (session.get("user_notes") or "").strip()
    if user_notes:
        lines.extend(["User Notes", user_notes, ""])

    notes_text = (session.get("notes_text") or "").strip()
    if notes_text:
        lines.extend(["Notes", notes_text, ""])

    lines.append("Transcript")
    for seg in segments:
        timestamp = format_export_timestamp(seg.get("start_time"))
        text = seg.get("text") or ""
        speaker = _segment_speaker_label(seg)
        if speaker:
            lines.append(f"{timestamp}  [{speaker}] {text}")
        else:
            lines.append(f"{timestamp}  {text}")

    return "\n".join(lines)


logger = logging.getLogger(__name__)


def export_to_json(
    segments: list[dict[str, Any]],
    output_path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Exporta transcripción a formato JSON estructurado.

    Args:
        segments: Lista de segmentos con 'start', 'end', 'text'
        output_path: Ruta donde guardar el archivo JSON
        metadata: Metadata adicional (model, language, etc.)
    """
    # Calcular duración total
    duration_seconds = 0.0
    if segments:
        last_segment = segments[-1]
        duration_seconds = last_segment.get("end", 0.0)

    # Metadata por defecto
    default_metadata = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "duration_seconds": duration_seconds,
    }
    if metadata:
        default_metadata.update(metadata)

    # Estructura JSON
    output_data = {
        "metadata": default_metadata,
        "segments": segments,
    }

    # Escribir archivo
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Exported JSON transcript to: %s", output_path)
    except Exception as e:
        logger.error("Error exporting JSON: %s", e, exc_info=True)
        raise


def export_to_txt(
    segments: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Exporta transcripción a formato TXT simple.

    Args:
        segments: Lista de segmentos con 'start', 'end', 'text'
        output_path: Ruta donde guardar el archivo TXT
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for segment in segments:
                start_time = segment.get("start", 0.0)
                text = segment.get("text", "")
                # Formatear timestamp como HH:MM:SS.mmm (con milisegundos para precisión)
                hours = int(start_time // 3600)
                minutes = int((start_time % 3600) // 60)
                seconds = int(start_time % 60)
                millis = int((start_time % 1) * 1000)
                timestamp = f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
                f.write(f"[{timestamp}] {text}\n")
        logger.info("Exported TXT transcript to: %s", output_path)
    except Exception as e:
        logger.error("Error exporting TXT: %s", e, exc_info=True)
        raise


def _format_timestamp_srt(seconds: float) -> str:
    """
    Formatea un timestamp en formato SRT (HH:MM:SS,mmm).

    Args:
        seconds: Tiempo en segundos

    Returns:
        String formateado como HH:MM:SS,mmm
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def export_to_srt(
    segments: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Exporta transcripción a formato SRT (subtítulos).

    Args:
        segments: Lista de segmentos con 'start', 'end', 'text'
        output_path: Ruta donde guardar el archivo SRT
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            index = 1
            for segment in segments:
                start_time = segment.get("start", 0.0)
                end_time = segment.get("end", start_time)
                text = segment.get("text", "").strip()

                if not text:
                    continue

                # Formatear timestamps SRT
                start_str = _format_timestamp_srt(start_time)
                end_str = _format_timestamp_srt(end_time)

                # Escribir entrada SRT
                f.write(f"{index}\n")
                f.write(f"{start_str} --> {end_str}\n")
                f.write(f"{text}\n")
                f.write("\n")
                index += 1

        logger.info("Exported SRT transcript to: %s", output_path)
    except Exception as e:
        logger.error("Error exporting SRT: %s", e, exc_info=True)
        raise


def _format_timestamp_markdown(seconds: float) -> str:
    """
    Formatea un timestamp en formato Markdown (HH:MM:SS).

    Args:
        seconds: Tiempo en segundos

    Returns:
        String formateado como HH:MM:SS
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def export_to_markdown(
    segments: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Exporta transcripción a formato Markdown.

    Args:
        segments: Lista de segmentos con 'start', 'end', 'text'
        output_path: Ruta donde guardar el archivo Markdown
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            # Header principal
            f.write("# Transcripción\n\n")

            # Escribir cada segmento como sección
            for segment in segments:
                start_time = segment.get("start", 0.0)
                text = segment.get("text", "").strip()
                speaker = segment.get("speaker")

                if not text:
                    continue

                # Formatear timestamp
                timestamp = _format_timestamp_markdown(start_time)

                # Escribir como sección con timestamp
                if speaker:
                    f.write(f"## [{timestamp}] [{speaker}] {text}\n\n")
                else:
                    f.write(f"## [{timestamp}] {text}\n\n")

        logger.info("Exported Markdown transcript to: %s", output_path)
    except Exception as e:
        logger.error("Error exporting Markdown: %s", e, exc_info=True)
        raise
