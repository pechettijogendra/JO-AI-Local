"""Deterministic local intent parsing — pure text to action plans.

These helpers turn common phrasings ("click Save", "draw an arrow from ...",
"press ctrl+s", "open notepad then type hello") into the same action dicts the
model planner would emit, without asking a 0.6-4B model to do routing. They are
pure functions: no desktop, filesystem or model access, so they are cheap to
test and safe to call from any layer.

``JOApp`` keeps thin delegating wrappers so existing call sites (and tests)
are unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

ACTION_KEYWORDS = (
    "create", "write", "make a file", "make a script", "generate a file",
    "edit", "modify", "patch", "fix the file", "delete",
    "run ", "execute", "start ", "launch ", "pytest", "npm test",
    "click", "press", "type ", "scroll", "focus",
    "commit", "push", "git ",
    "screenshot", "capture screen", "take a screenshot",
)

REQUEST_PREFIX = r"^(?:(?:please|can you|could you|would you|jo)\s+)+"
DOCUMENT_EXT = re.compile(
    r"\.(?:py|txt|md|json|js|ts|tsx|jsx|html?|css|csv|xml|ya?ml|toml|ini|log|bat|cmd|ps1|sh|"
    r"pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|zip|7z)$",
    re.IGNORECASE,
)


def strip_request_prefix(text: str) -> str:
    cleaned = re.sub(REQUEST_PREFIX, "", str(text or "").strip(), flags=re.IGNORECASE)
    return cleaned.strip().rstrip(".").strip()


def split_multi_step(text: str) -> list[str]:
    parts = re.split(r"\s*(?:;|\band\s+then\b|\bthen\b)\s*", str(text or "").strip(), flags=re.IGNORECASE)
    return [part.strip(" ,") for part in parts if part and part.strip(" ,")]


def unquote(text: str) -> str:
    value = str(text or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


# ---------- on-screen drawing annotations ----------

def plan_annotation_command(text: str) -> list[dict[str, Any]] | None:
    """Parse drawing-overlay commands: arrows, boxes, circles, text notes."""
    s = strip_request_prefix(text)
    if not s:
        return None
    low = s.lower().strip()
    if re.fullmatch(
        r"(?:clear|remove|erase|delete)\s+(?:the\s+|all\s+)?(?:screen\s+)?"
        r"(?:annotations?|drawings?|marks?|overlay|highlights?|guides?)",
        low,
    ):
        return [{"tool": "clear_annotations", "args": {}}]

    def _annotation(item: dict) -> list[dict[str, Any]]:
        return [{"tool": "screen_annotation", "args": {"annotations": [item]}}]

    label_tail = (
        r"(?:\s+(?:with\s+)?(?:the\s+)?(?:label|text)\s+"
        r"(?:'([^']*)'|\"([^\"]*)\"))?"
    )

    m = re.match(
        r"^(?:draw|add|put)\s+(?:an?\s+)?(?:(?:blue|white|red|yellow)\s+)?arrow\s+"
        r"(?:from\s+)?(-?\d+)\s*[, ]\s*(-?\d+)\s*(?:to|->|=>|-|,)\s*"
        r"(-?\d+)\s*[, ]\s*(-?\d+)" + label_tail + r"$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "arrow",
            "x1": int(m.group(1)),
            "y1": int(m.group(2)),
            "x2": int(m.group(3)),
            "y2": int(m.group(4)),
            "label": m.group(5) or m.group(6) or "",
        })

    m = re.match(
        r"^(?:draw|add|put)\s+(?:an?\s+)?(?:box|rectangle|rect)\s+"
        r"(?:around\s+|from\s+|at\s+)?(-?\d+)\s*[, ]\s*(-?\d+)\s*(?:to|,|-)\s*"
        r"(-?\d+)\s*[, ]\s*(-?\d+)" + label_tail + r"$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "box",
            "left": int(m.group(1)),
            "top": int(m.group(2)),
            "right": int(m.group(3)),
            "bottom": int(m.group(4)),
            "label": m.group(5) or m.group(6) or "",
        })

    m = re.match(
        r"^(?:draw|add|put)\s+(?:an?\s+)?(?:circle|ellipse)\s+"
        r"(?:at\s+|around\s+|on\s+)?(-?\d+)\s*[, ]\s*(-?\d+)"
        r"(?:\s*,?\s*(?:with\s+)?(?:radius|r)\s*=?\s*(\d+))?" + label_tail + r"$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "circle",
            "cx": int(m.group(1)),
            "cy": int(m.group(2)),
            "r": int(m.group(3) or 50),
            "label": m.group(4) or m.group(5) or "",
        })

    m = re.match(
        r"^(?:draw|add|put|write)\s+(?:the\s+|a\s+)?(?:text|note|label)?\s*"
        r"['\"](.+?)['\"]\s+(?:at|on)\s+(-?\d+)\s*[, ]\s*(-?\d+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "text",
            "text": m.group(1),
            "x": int(m.group(2)),
            "y": int(m.group(3)),
        })

    m = re.match(
        r"^(?:annotate|label|note)\s+['\"](.+?)['\"]\s+(?:at|on)\s+"
        r"(-?\d+)\s*[, ]\s*(-?\d+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "text",
            "text": m.group(1),
            "x": int(m.group(2)),
            "y": int(m.group(3)),
        })

    m = re.match(
        r"^(?:annotate|label|note)\s+(-?\d+)\s*[, ]\s*(-?\d+)\s+"
        r"(?:with|as)\s+['\"](.+?)['\"]$",
        s,
        re.IGNORECASE,
    )
    if m:
        return _annotation({
            "type": "text",
            "x": int(m.group(1)),
            "y": int(m.group(2)),
            "text": m.group(3),
        })
    return None


# ---------- keyboard / hotkey commands ----------

def plan_key_command(text: str) -> list[dict[str, Any]] | None:
    """Plan ``press enter`` / ``press ctrl+s`` / ``hotkey ctrl+shift+esc``."""
    s = strip_request_prefix(text)
    if not s:
        return None
    try:
        from jo_ai.desktop_input import is_key_spec, parse_hotkey
    except Exception:  # noqa: BLE001
        return None
    m = re.match(r"^(?:hotkey|shortcut|key\s*combination|combo)\s+(.+)$", s, re.IGNORECASE)
    if m:
        raw = unquote(m.group(1))
        tokens = [token for token in re.split(r"\s*\+\s*|\s+", raw.lower()) if token]
        if not tokens or len(tokens) > 5:
            return None
        if len(tokens) == 1:
            return [{"tool": "press_key", "args": {"key": tokens[0]}}]
        return [{"tool": "hotkey", "args": {"keys": tokens}}]
    m = re.match(
        r"^(?:press|hit|send)\s+(?:the\s+)?(?:key\s+|hotkey\s+|shortcut\s+)?(.+?)(?:\s+key)?$",
        s,
        re.IGNORECASE,
    )
    if not m:
        return None
    raw = unquote(m.group(1))
    combo = re.sub(r"\s*\+\s*", "+", raw.strip().lower())
    if not is_key_spec(combo):
        return None
    try:
        tokens = parse_hotkey(combo)
    except Exception:  # noqa: BLE001
        return None
    if len(tokens) > 1:
        return [{"tool": "hotkey", "args": {"keys": tokens}}]
    return [{"tool": "press_key", "args": {"key": tokens[0]}}]


# ---------- raw pointer commands ----------

def plan_pointer_command(text: str) -> list[dict[str, Any]] | None:
    """Plan raw pointer commands (coordinates / wheel) without UIA targets."""
    s = strip_request_prefix(text)
    if not s:
        return None
    m = re.match(
        r"^move\s+(?:the\s+)?(?:mouse|pointer|cursor)\s+to\s+(-?\d+)\s*[, ]\s*(-?\d+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{"tool": "move_mouse", "args": {"x": int(m.group(1)), "y": int(m.group(2))}}]
    m = re.match(
        r"^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d+)(?:\s+(?:steps?|notches?|clicks?))?)?$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{
            "tool": "scroll",
            "args": {"direction": m.group(1).lower(), "amount": int(m.group(2) or 3)},
        }]
    m = re.match(
        r"^(?:(double|triple|right|middle)\s+)?click(?:\s+(?:at|on))?\s+(-?\d+)\s*[, ]\s*(-?\d+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        kind = (m.group(1) or "").lower()
        button = kind if kind in {"right", "middle"} else "left"
        clicks = {"double": 2, "triple": 3}.get(kind, 1)
        return [{
            "tool": "click",
            "args": {
                "x": int(m.group(2)),
                "y": int(m.group(3)),
                "button": button,
                "clicks": clicks,
            },
        }]
    if s.lower() == "click":
        return [{"tool": "click", "args": {}}]
    m = re.match(
        r"^drag\s+(?:the\s+)?(?:mouse\s+|pointer\s+)?(?:from\s+)?(-?\d+)\s*[, ]\s*(-?\d+)"
        r"\s+(?:to|->|=>)\s+(-?\d+)\s*[, ]\s*(-?\d+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{
            "tool": "drag",
            "args": {
                "x1": int(m.group(1)),
                "y1": int(m.group(2)),
                "x2": int(m.group(3)),
                "y2": int(m.group(4)),
            },
        }]
    return None


# ---------- windows / files / apps ----------

def plan_global_command(text: str) -> list[dict[str, Any]] | None:
    """Parse one global desktop/window/file command into action dicts."""
    key_plan = plan_key_command(text)
    if key_plan:
        return key_plan
    pointer_plan = plan_pointer_command(text)
    if pointer_plan:
        return pointer_plan
    s = strip_request_prefix(text)
    if not s:
        return None
    low = s.lower()

    if re.match(
        r"^(?:list|show|what)\s+(?:are\s+)?(?:the\s+)?(?:all\s+)?(?:open\s+)?windows(?:\s+are\s+open)?\??$",
        low,
    ) or low in {"list windows", "open windows", "what windows are open"}:
        return [{"tool": "list_windows", "args": {}}]

    m = re.match(
        r"^(?:switch\s+to|focus(?:\s+on)?|activate(?:\s+window)?|go\s+to)\s+"
        r"(?:the\s+)?(?:window\s+|app(?:lication)?\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{"tool": "focus_window", "args": {"title": unquote(m.group(1))}}]

    m = re.match(
        r"^(?:close|quit)\s+(?:the\s+)?(?:(?:window|app|application)\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        target = unquote(m.group(1)).strip()
        if target.lower() not in {
            "window", "the window", "app", "the app", "application", "it", "this",
        }:
            return [{"tool": "close_window", "args": {"title": target}}]

    m = re.match(
        r"^(?:open|launch|start)\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        target = unquote(m.group(1))
        if (
            target
            and "://" not in target
            and " and " not in f" {target.lower()} "
            and "/" not in target
            and "\\" not in target
            and not DOCUMENT_EXT.search(target)
        ):
            return [{"tool": "open_app", "args": {"app": target}}]

    m = re.match(
        r"^(?:create|make|new)\s+(?:a\s+|new\s+)?(?:folder|directory)\s+(?:named\s+|called\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{"tool": "make_folder", "args": {"path": unquote(m.group(1))}}]

    m = re.match(
        r"^(?:list|show)\s+(?:the\s+)?(?:folder|directory)\s+(?:contents\s+of\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{"tool": "list_folder", "args": {"path": unquote(m.group(1))}}]

    m = re.match(
        r"^copy\s+(?:(?:the\s+)?(?:file|folder)\s+)?(.+?)\s+to\s+(.+)$", s, re.IGNORECASE
    )
    if m:
        return [{
            "tool": "copy_path",
            "args": {"source": unquote(m.group(1)), "destination": unquote(m.group(2))},
        }]

    m = re.match(
        r"^(?:move|rename)\s+(?:(?:the\s+)?(?:file|folder)\s+)?(.+?)\s+to\s+(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [{
            "tool": "move_path",
            "args": {"source": unquote(m.group(1)), "destination": unquote(m.group(2))},
        }]

    m = re.match(
        r"^(?:delete|remove)\s+(?:(?:the\s+)?(?:file|folder|directory)\s+)?(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        target = unquote(m.group(1)).strip()
        if target.lower() not in {
            "the file", "a file", "the folder", "a folder",
            "the directory", "a directory", "file", "folder", "directory",
        }:
            return [{"tool": "delete_path", "args": {"path": target}}]

    # Raw typing into the focused control. UIA-targeted "type X into Y" is
    # handled earlier (or falls through to model planning in multi-step).
    m = re.match(r"^(?:type|write)\s+(.+)$", s, re.IGNORECASE)
    if m:
        rest = m.group(1).strip()
        if rest and not re.search(r"\s+(?:into|in)\s+", f" {rest.lower()} "):
            return [{"tool": "keyboard_type", "args": {"text": unquote(rest)}}]
    return None


def plan_multi_step(parts: list[str]) -> list[dict[str, Any]] | None:
    """Return a combined plan only if *every* part is a local command."""
    if not parts or len(parts) > 10:
        return None
    planned: list[dict[str, Any]] = []
    for part in parts:
        step_plan = plan_global_command(part)
        if not step_plan:
            return None
        planned.extend(step_plan)
    return planned


# ---------- intent classifiers ----------

def wants_desktop_action(text: str) -> bool:
    return bool(re.match(
        r"^\s*(?:(?:please|can you|could you|would you)\s+)*"
        r"(?:click|press|type|enter|scroll|select|activate)\b",
        text,
        re.IGNORECASE,
    ))


def wants_action(text: str) -> bool:
    low = text.lower()
    if low.startswith("/"):
        return False
    return any(kw in low for kw in ACTION_KEYWORDS)


SCREEN_QUESTION_RE = re.compile(
    r"(?:"
    r"\b(?:can|could|do)\s+you\s+see\s+(?:my\s+|the\s+)?(?:screen|desktop|display|monitor)\b"
    r"|\bwhat\s+(?:are\s+you|do\s+you)\s+see(?:ing)?\b"
    r"|\bwhat\s+can\s+you\s+see\b"
    r"|\b(?:what's|what\s+is)\s+(?:currently\s+)?(?:on|in)\s+(?:my\s+|the\s+)?(?:screen|desktop|display|monitor)\b"
    r"|\bwhat\s+am\s+i\s+(?:looking\s+at|seeing)\b"
    r"|\b(?:describe|read|analy[sz]e|look\s+at|check)\s+(?:my\s+|the\s+)?(?:screen|desktop|display)\b"
    r"|\b(?:tell\s+me|show\s+me)\s+what(?:'s|\s+is)\s+(?:on|in)\s+(?:my\s+|the\s+)?(?:screen|desktop)\b"
    r"|\bwhat(?:'s|\s+is)\s+(?:currently\s+)?(?:showing|visible)\s+on\s+(?:my\s+|the\s+)?(?:screen|desktop)\b"
    r")",
    re.IGNORECASE,
)

DEEPER_SCREEN_RE = re.compile(
    r"^(?:(?:please|jo|ok(?:ay)?|now)[,\s]+)*"
    r"(?:go\s+deeper|deeper|more\s+detail(?:s)?|in\s+more\s+detail|look\s+(?:closer|more\s+carefully|again)"
    r"|analy[sz]e\s+(?:it\s+)?(?:more|deeper|in\s+detail|fully)|elaborate|expand"
    r"|tell\s+me\s+more(?:\s+about\s+(?:it|that|the\s+screen))?|what\s+else(?:\s+can\s+you\s+see)?"
    r"|anything\s+else|continue|keep\s+going|more|zoom\s+in)"
    r"(?:\s+(?:please|on\s+the\s+screen|about\s+the\s+screen|about\s+it|about\s+that))?\??$",
    re.IGNORECASE,
)


def wants_screen_question(text: str) -> bool:
    """True for chat questions about what is currently visible on screen."""
    raw = str(text or "").strip()
    if not raw or raw.startswith("/"):
        return False
    low = raw.lower()
    # Explicit screenshot/capture commands stay with the deterministic tools.
    if "screenshot" in low or "capture" in low:
        return False
    return bool(SCREEN_QUESTION_RE.search(raw))


def wants_deeper_screen(text: str) -> bool:
    """True for short follow-ups asking for a deeper look at the same screen."""
    raw = str(text or "").strip()
    if not raw or raw.startswith("/"):
        return False
    return bool(DEEPER_SCREEN_RE.match(raw))


# ---------- VLM answer cleanup ----------

BULLET_RE = re.compile(r"^(?:[-*\u2022]|\d+[.)])\s+")


def split_answer_units(text: str) -> list[str]:
    """Split a VLM answer into sentences, keeping bullet lines intact."""
    units: list[str] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if BULLET_RE.match(line):
            units.append(line)
        else:
            units.extend(
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+", line)
                if part.strip()
            )
    return units


def normalize_unit(unit: str) -> str:
    stripped = BULLET_RE.sub("", str(unit or ""))
    return re.sub(r"\s+", " ", stripped).strip().strip('"').casefold()


def clean_vision_answer(text: str, *, previous_answer: str = "") -> str:
    """Remove VLM repetition loops and, for deeper follow-ups, old sentences.

    Small local VLMs sometimes fall into a loop that repeats the same
    sentence until the token budget runs out.  Duplicate sentences are
    dropped; in deeper mode sentences already said in the previous answer
    are dropped too so only genuinely new detail is returned (an empty
    result tells the caller nothing new was found).
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    previous = {
        normalize_unit(unit)
        for unit in split_answer_units(previous_answer)
    } if previous_answer else set()
    seen: set[str] = set()
    kept: list[str] = []
    for unit in split_answer_units(raw):
        key = normalize_unit(unit)
        if not key:
            continue
        if key in seen or key in previous:
            continue
        seen.add(key)
        kept.append(unit)
    return "\n".join(kept).strip()


def screen_question_prompt(text: str, *, previous: dict | None = None, deeper: bool = False) -> str:
    """Turn a chat question into a clear, detail-seeking VLM prompt."""
    stripped = str(text or "").strip()
    looks_like_question = bool(
        re.search(
            r"\b(?:what|which|describe|read|tell|how\s+many|who|where|when|why|list|summarize|summarise|analy[sz]e|explain|check)\b",
            stripped,
            re.IGNORECASE,
        )
    )
    if not looks_like_question:
        stripped += (
            " Look at the whole screen carefully, then tell me in detail what is actually visible: "
            "the active application and window title, layout, important visible text, controls, "
            "selection/focus and anything unusual. Only state what you can really see."
        )
    if deeper and previous:
        prior_q = str(previous.get("question") or "").strip()
        prior_a = str(previous.get("answer") or "").strip()
        stripped = (
            "You are looking at fresh screenshots of the same live screen: the first is the "
            "full screen and the second, when present, is a zoomed-in center crop for reading "
            "fine detail. "
            f"The user previously asked: {prior_q!r}. "
            f"Your previous answer was: {prior_a[:1200]!r}. "
            "The user now asks for a DEEPER analysis. Re-examine the fresh screenshot closely and "
            f"respond to: {stripped!r}. Do not repeat the previous answer; add new, specific and "
            "verifiable observations: exact visible text/labels/numbers, states of controls, "
            "errors or warnings, layout details, and what the user is likely doing. "
            "If something is not readable, say so."
        )
    return stripped


# ---------- starter file content ----------

def starter_content(path: str, description: str, lang: str) -> str:
    """Generate sensible starter content for a new file."""
    name = Path(path).stem
    if lang == ".py":
        header = f'""" {name} — created by JO AI. """\n\n'
        if description:
            header += f'# Request: {description}\n\n'
        if "test" in name.lower() or "test" in description.lower():
            return header + "def test_placeholder():\n    assert True\n"
        return header + "def main():\n    print('Hello from JO AI')\n\n\nif __name__ == '__main__':\n    main()\n"
    if lang in {".js", ".ts"}:
        return f"// {name} — created by JO AI\nconsole.log('Hello from JO AI');\n"
    if lang in {".html", ".htm"}:
        return "<!DOCTYPE html>\n<html>\n<head><meta charset='utf-8'><title>JO AI</title></head>\n<body>\n  <h1>Hello from JO AI</h1>\n</body>\n</html>\n"
    if lang == ".md":
        return f"# {name}\n\n{description or 'Created by JO AI.'}\n"
    return description + "\n" if description else ""
