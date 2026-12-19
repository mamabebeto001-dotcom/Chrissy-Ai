"""Baseline static code review checks; this is not a substitute for language-specific tooling."""
import re
from dataclasses import asdict, dataclass


@dataclass
class Finding:
    rule_id: str
    severity: str
    line: int
    message: str
    recommendation: str


RULES = [
    ("possible-secret", "critical", re.compile(r"(?i)(api[_-]?key|secret|password|token)\\s*[:=]\\s*['\"][^'\"]{8,}['\"]"), "A credential-like literal may be committed.", "Move secrets to environment variables and rotate exposed credentials."),
    ("dynamic-eval", "high", re.compile(r"\\beval\\s*\\("), "Dynamic eval can execute untrusted input.", "Avoid eval; use explicit parsing or safe dispatch."),
    ("debugger", "low", re.compile(r"\\bdebugger\\s*;?"), "A debugger statement remains in the code.", "Remove debugger statements before release."),
    ("todo", "info", re.compile(r"\\b(TODO|FIXME)\\b"), "An unfinished-work marker is present.", "Resolve or track this item before release."),
]


def analyze_code(source: str, language: str = "auto") -> dict:
    if not source.strip():
        raise ValueError("Code must not be empty.")
    if len(source) > 100_000:
        raise ValueError("Code exceeds the 100,000 character limit.")
    findings: list[Finding] = []
    for number, line in enumerate(source.splitlines(), start=1):
        for rule_id, severity, pattern, message, recommendation in RULES:
            if pattern.search(line):
                findings.append(Finding(rule_id, severity, number, message, recommendation))
    counts = {level: sum(item.severity == level for item in findings) for level in ("critical", "high", "medium", "low", "info")}
    return {
        "language": language,
        "lines": len(source.splitlines()),
        "findings": [asdict(item) for item in findings],
        "summary": counts,
        "notice": "Baseline pattern-based review only. It does not parse or execute code and cannot prove code is secure.",
    }
