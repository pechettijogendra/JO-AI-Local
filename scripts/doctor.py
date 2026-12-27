"""JO AI environment pre-flight check.

Run this from the project root:

    python scripts/doctor.py

It verifies Python architecture, GenieX CLI, cached models, and local server
health before you start building.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

GENIEX_URL = "http://127.0.0.1:18181/v1/chat/completions"


def check_python() -> list[str]:
    issues: list[str] = []
    arch = platform.machine()
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Python architecture: {arch}")
    if "ARM" not in arch.upper() and "ARM64" not in arch.upper():
        issues.append(f"Python is not ARM64 ({arch}). JO AI targets Windows ARM64.")
    else:
        print("  OK: ARM64 Python detected.")
    return issues


def _run(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    """Run a command, tolerating non-UTF8 bytes in Windows console output."""
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        errors="replace",
    )


def _find_geniex() -> str | None:
    """Locate the GenieX CLI on PATH or in its default Windows install folder."""
    found = shutil.which("geniex")
    if found:
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "GenieX CLI" / "geniex.exe",
        Path.home() / "AppData" / "Local" / "GenieX CLI" / "geniex.exe",
        Path.home() / "Downloads" / "geniex-cli.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _partial_downloads() -> list[str]:
    """Model folders under the GenieX cache that still contain .progress files."""
    cache = Path.home() / ".cache" / "geniex" / "models"
    partial: list[str] = []
    try:
        for model_dir in cache.glob("*/*"):
            if model_dir.is_dir() and any(model_dir.rglob("*.progress")):
                partial.append(model_dir.name)
    except OSError:
        pass
    return sorted(partial)


def check_geniex_cli() -> list[str]:
    issues: list[str] = []
    geniex_path = _find_geniex()
    if not geniex_path:
        issues.append("geniex CLI not found in PATH or the default install folder.")
        print("geniex CLI: NOT FOUND")
        return issues
    print(f"geniex CLI: {geniex_path}")
    try:
        result = _run([geniex_path, "--version"], timeout=15)
        if result.returncode == 0:
            version = (result.stdout or result.stderr).strip()
            print(f"  version: {version or '(no output)'}")
        else:
            issues.append(f"geniex --version failed: {result.stderr.strip()}")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"Could not run geniex: {exc}")
    return issues


def list_models() -> list[str]:
    issues: list[str] = []
    print("\nCached GenieX models:")
    geniex_path = _find_geniex()
    partial = _partial_downloads()
    if partial:
        print("  Download in progress (incomplete): " + ", ".join(partial))
    if not geniex_path:
        issues.append("Could not list models because the geniex CLI was not found.")
        print("  (could not list models)")
        return issues
    try:
        result = _run([geniex_path, "list"], timeout=30)
        if result.returncode != 0:
            issues.append(f"geniex list failed: {result.stderr.strip()}")
            print("  (could not list models)")
            return issues
        output = (result.stdout or "").strip()
        if not output:
            print("  (no models cached)")
            issues.append("No models cached. Run: geniex pull <model-id>")
        else:
            print(output)
    except Exception as exc:  # noqa: BLE001
        issues.append(f"Could not run geniex list: {exc}")
    return issues


def check_server() -> list[str]:
    issues: list[str] = []
    print("\nLocal server check:")
    try:
        payload = {
            "model": "local-check",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 5,
            "stream": False,
        }
        request = Request(
            GENIEX_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8", errors="replace")
        print(f"  OK: GenieX server is responding at {GENIEX_URL} (HTTP {response.status})")
        print(f"  Response: {body[:200]}")
    except HTTPError as exc:
        # HTTP 4xx/5xx means the server IS running — it just rejected our
        # test payload (e.g. unknown model). That's fine for connectivity.
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        print(f"  Server reachable (HTTP {exc.code}): {body[:200]}")
        if exc.code >= 500:
            issues.append(f"GenieX server error: HTTP {exc.code}")
    except URLError as exc:
        print("  Server not reachable.")
        issues.append(
            "GenieX server is not running. Start it in another terminal:\n"
            "    geniex serve\n"
            "Then re-run this check."
        )
    except Exception as exc:  # noqa: BLE001
        issues.append(f"Could not reach GenieX server: {exc}")
    return issues


def check_optional_packages() -> None:
    """Informational check for the web dashboard / vision / offline voice stack."""
    import importlib.util

    print("\nOptional feature packages:")
    groups = {
        "Dashboard (FastAPI)": ["fastapi", "uvicorn", "multipart"],
        "Screen capture (MSS)": ["mss", "numpy", "PIL"],
        "Offline voice (Whisper)": ["sounddevice", "faster_whisper", "ctranslate2"],
    }
    for label, modules in groups.items():
        states = []
        for module in modules:
            installed = importlib.util.find_spec(module) is not None
            states.append(f"{module}={'OK' if installed else 'missing'}")
        print(f"  {label}: " + ", ".join(states))
    print("  Install everything with: python -m pip install -e .[web]")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    print("=" * 60)
    print("JO AI - Environment Doctor")
    print("=" * 60)

    all_issues: list[str] = []
    all_issues.extend(check_python())
    all_issues.extend(check_geniex_cli())
    all_issues.extend(list_models())
    check_optional_packages()
    all_issues.extend(check_server())

    print("\n" + "=" * 60)
    if all_issues:
        print("ISSUES FOUND:")
        for issue in all_issues:
            print(f"  - {issue}")
        print("\nFix the issues above, then re-run: python scripts/doctor.py")
        sys.exit(1)
    else:
        print("All checks passed. You are ready to build JO AI.")


if __name__ == "__main__":
    main()
