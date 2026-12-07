"""Groq API wrapper + prompt loading + output validation."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"
MODEL_NAME = "openai/gpt-oss-120b"  # Groq production model (checked against console.groq.com/docs/models)
FALLBACK_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
LAST_MODEL_USED: str | None = None
MAX_SUMMARY_WORDS = 200


class LLMError(Exception):
    """User-friendly error for API / output problems."""


def _read_env_file(path: Path, name: str = "GROQ_API_KEY") -> str | None:
    """Minimal .env parser (used if python-dotenv is missing). Returns the value of `name` or None."""
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith(name) and "=" in line:
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value and "your_groq_api_key" not in value:
                    return value
    except OSError:
        pass
    return None


def _setting(name: str) -> str | None:
    """Look up a setting: st.secrets -> environment -> .env next to app.py."""
    try:
        import streamlit as st
        val = st.secrets.get(name)  # raises if no secrets file exists
        if val:
            return str(val).strip()
    except Exception:
        pass
    val = os.getenv(name)
    if val and "your_groq_api_key" not in val:
        return val.strip().strip('"').strip("'")
    return _read_env_file(Path(__file__).parent / ".env", name)


def get_api_key() -> str | None:
    """Key typed in the sidebar (this session only) -> secrets -> env -> .env. Never hardcoded."""
    try:
        import streamlit as st
        manual = st.session_state.get("manual_groq_key")
        if manual and manual.strip():
            return manual.strip()
    except Exception:
        pass
    return _setting("GROQ_API_KEY")


def get_model_name() -> str:
    return _setting("GROQ_MODEL") or MODEL_NAME


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise LLMError(f"Prompt file missing: prompts/{name}.txt")
    return path.read_text(encoding="utf-8")


def _is_model_missing(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("NotFound" in type(exc).__name__ or "decommission" in msg
            or "model_not_found" in msg or "does not exist" in msg or "no longer supported" in msg)


def _call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    global LAST_MODEL_USED
    api_key = get_api_key()
    if not api_key:
        raise LLMError("GROQ_API_KEY not found. Paste it in the sidebar, or add it to Streamlit secrets or a .env file next to app.py.")
    try:
        from groq import Groq
    except ImportError:
        raise LLMError("The `groq` package is not installed. Run `pip install -r requirements.txt`.")

    client = Groq(api_key=api_key, timeout=60.0)
    candidates = [get_model_name()] + [m for m in FALLBACK_MODELS if m != get_model_name()]
    resp, tried = None, []
    for model in candidates:
        kwargs = dict(
            model=model, temperature=temperature,
            max_tokens=4000,  # reasoning models spend part of this on hidden thinking
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
        )
        if model.startswith("openai/gpt-oss"):
            kwargs["extra_body"] = {"reasoning_effort": "low"}  # faster, cheaper, enough for reporting
        try:
            resp = client.chat.completions.create(**kwargs)
            LAST_MODEL_USED = model
            break
        except Exception as exc:  # groq raises several subclasses; map to clear messages
            name, msg = type(exc).__name__, str(exc)
            if _is_model_missing(exc):
                tried.append(model)
                continue  # try the next current model
            if "AuthenticationError" in name or "401" in msg:
                raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.")
            if "RateLimit" in name or "429" in msg:
                raise LLMError("Groq rate limit reached (429). Wait a minute and try again.")
            if "Timeout" in name or "Connection" in name:
                raise LLMError("Could not reach Groq (network/timeout). Check your connection and retry.")
            raise LLMError(f"Groq API error ({name}): {msg[:300]}")
    if resp is None:
        raise LLMError("None of these models are available on Groq: " + ", ".join(tried)
                       + ". Set GROQ_MODEL to a current model from console.groq.com/docs/models.")

    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not text:
        raise LLMError("The model returned an empty response. Please try again.")
    return text


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def generate_summary(payload: dict) -> str:
    system = load_prompt("system")
    user = load_prompt("executive_summary").replace("{{DATA}}", json.dumps(payload, indent=1))
    text = _call_groq(system, user)
    if _word_count(text) > MAX_SUMMARY_WORDS:  # one stricter retry, then fail clearly
        text = _call_groq(
            system,
            user + f"\n\nYour previous answer exceeded {MAX_SUMMARY_WORDS} words. "
                   f"Rewrite it in at most 170 words.",
        )
    if _word_count(text) > MAX_SUMMARY_WORDS:
        raise LLMError(f"The model's summary exceeded {MAX_SUMMARY_WORDS} words twice. Please regenerate.")
    return text


def generate_budget_advice(payload: dict) -> str:
    system = load_prompt("system")
    user = load_prompt("budget_shifts").replace("{{DATA}}", json.dumps(payload, indent=1))
    text = _call_groq(system, user)
    known = {c["channel"].lower() for c in payload["channels"]}
    if not any(ch in text.lower() for ch in known):
        raise LLMError("The AI output did not reference any channel from your data. Please regenerate.")
    return text


def generate_slide_outline(payload: dict) -> str:
    system = load_prompt("system")
    user = load_prompt("slide_outline").replace("{{DATA}}", json.dumps(payload, indent=1))
    text = _call_groq(system, user)
    n = len(re.findall(r"(?im)^#{1,4}\s*slide\s*\d+", text))
    if n != 5:  # one retry
        text = _call_groq(system, user + "\n\nReturn EXACTLY 5 slides, each starting with '## Slide N: <title>'.")
        n = len(re.findall(r"(?im)^#{1,4}\s*slide\s*\d+", text))
    if n != 5:
        raise LLMError(f"Expected a 5-slide outline but the model returned {n}. Please regenerate.")
    return text


BUILD = "2026-12-07-model-fix"


def _mask(key: str | None) -> str:
    return "not found" if not key else f"found ({len(key)} chars, starts '{key[:4]}…')"


def diagnose() -> list[str]:
    """Plain-text report of where the key is / isn't. Never prints the full key."""
    import platform
    import sys
    out = [f"llm.py build: {BUILD}", f"Python: {sys.executable} ({platform.python_version()})"]
    try:
        import streamlit as st
        manual = st.session_state.get("manual_groq_key")
        out.append(f"Sidebar box: {_mask(manual.strip() if manual else None)}")
        try:
            out.append(f"st.secrets: {_mask(st.secrets.get('GROQ_API_KEY'))}")
        except Exception as exc:
            out.append(f"st.secrets: no secrets file ({type(exc).__name__})")
    except Exception:
        out.append("streamlit not importable")
    env_val = os.getenv("GROQ_API_KEY")
    out.append(f"Environment variable: {_mask(env_val)}")
    env_path = Path(__file__).parent / ".env"
    out.append(f".env expected at: {env_path}")
    if env_path.exists():
        out.append(f".env file: exists, key line {_mask(_read_env_file(env_path))}")
    else:
        siblings = [p.name for p in env_path.parent.iterdir() if p.name.lower().startswith(".env")]
        out.append(f".env file: NOT FOUND. Env-like files in that folder: {siblings or 'none'}")
    try:
        import groq as _g
        out.append(f"groq package: installed {getattr(_g, '__version__', '')}")
    except ImportError:
        out.append("groq package: NOT INSTALLED in this Python -> run: python -m pip install groq")
    out.append(f"Model: {get_model_name()}")
    return out


def test_connection() -> tuple[bool, str]:
    """Tiny live call that reports the raw Groq error text, so the real cause is visible."""
    try:
        text = _call_groq("Reply with one word.", "Say OK", temperature=0)
        return True, f"Connected using `{LAST_MODEL_USED}`. Model replied: {text[:40]!r}"
    except LLMError as exc:
        return False, str(exc)
