"""Rule-based AI code reviewer for unified diffs: parser, checks, ranking, markdown report."""

import re
from dataclasses import dataclass

MAX_LINE_LENGTH = 100

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
SEVERITY_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1}

# (rule name, severity, pattern or None for length check, message)
RULES = (
    (
        "eval-exec",
        "critical",
        re.compile(r"(?<![\w.])(?:eval|exec)\s*\("),
        "Avoid eval/exec on untrusted input; use safe parsing or explicit dispatch.",
    ),
    (
        "bare-except",
        "high",
        re.compile(r"^\s*except\s*:"),
        "Bare except swallows KeyboardInterrupt/SystemExit; catch a specific exception.",
    ),
    (
        "mutable-default",
        "medium",
        re.compile(r"^\s*def\s+\w+\s*\([^)]*=\s*(?:\[\]|\{\}|set\(\)|dict\(\)|list\(\))"),
        "Mutable default argument is shared across calls; default to None and build inside.",
    ),
    (
        "todo-fixme",
        "low",
        re.compile(r"#.*\b(?:TODO|FIXME|XXX|HACK)\b"),
        "Resolve or track the TODO/FIXME before merging.",
    ),
    (
        "print-in-library",
        "low",
        re.compile(r"^\s*print\s*\("),
        "Prefer logging over print in library code.",
    ),
    (
        "long-line",
        "low",
        None,
        f"Line exceeds {MAX_LINE_LENGTH} characters; split it for readability.",
    ),
)


@dataclass
class AddedLine:
    file: str
    line: int
    content: str


@dataclass
class Finding:
    file: str
    line: int
    rule: str
    severity: str
    message: str
    snippet: str


def parse_unified_diff(diff_text: str) -> list[AddedLine]:
    """Extract added lines with their new-file line numbers from a unified diff."""
    added: list[AddedLine] = []
    current_file = None
    new_line = 0
    for raw in (diff_text or "").splitlines():
        if raw.startswith("diff --git"):
            current_file = None
        elif raw.startswith("+++ "):
            path = raw[4:].split("\t")[0].strip()
            if path == "/dev/null":
                current_file = None
            elif path.startswith("b/"):
                current_file = path[2:]
            else:
                current_file = path
        elif raw.startswith("--- ") or raw.startswith("\\"):
            continue
        elif raw.startswith("@@"):
            match = HUNK_RE.match(raw)
            if match:
                new_line = int(match.group(1))
            else:
                current_file = None
        elif current_file is None:
            continue
        elif raw.startswith("+"):
            added.append(AddedLine(current_file, new_line, raw[1:]))
            new_line += 1
        elif raw.startswith("-"):
            continue
        elif raw.startswith(" "):
            new_line += 1
    return added


def review_diff(diff_text: str) -> list[Finding]:
    """Run all rules over added lines and return findings ranked by severity."""
    findings: list[Finding] = []
    for line in parse_unified_diff(diff_text):
        content = line.content
        for name, severity, pattern, message in RULES:
            hit = len(content) > MAX_LINE_LENGTH if pattern is None else bool(pattern.search(content))
            if hit:
                findings.append(
                    Finding(
                        file=line.file,
                        line=line.line,
                        rule=name,
                        severity=severity,
                        message=message,
                        snippet=content.strip()[:80],
                    )
                )
    findings.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.file, f.line, f.rule))
    return findings


def report_markdown(findings: list[Finding]) -> str:
    """Render findings as a markdown report with a severity summary."""
    lines = ["# Code Review Report", ""]
    if not findings:
        lines.append("No issues found. Looks good to merge.")
        return "\n".join(lines) + "\n"
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.severity] = counts.get(finding.severity, 0) + 1
    summary = ", ".join(
        f"{sev}: {counts[sev]}" for sev in sorted(counts, key=lambda s: -SEVERITY_ORDER[s])
    )
    lines.append(f"Found **{len(findings)}** issue(s) ({summary}).")
    lines.append("")
    lines.append("| Severity | File | Line | Rule | Issue |")
    lines.append("|----------|------|------|------|-------|")
    for finding in findings:
        lines.append(
            f"| {finding.severity} | `{finding.file}` | {finding.line} | "
            f"`{finding.rule}` | {finding.message} |"
        )
    return "\n".join(lines) + "\n"
