"""Redact secrets before persisting or exporting data."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from session_rag.models import ArtifactRecord, SessionRecord


@dataclass(slots=True)
class RedactionRule:
    """One named secret pattern and its replacement."""

    name: str
    pattern: re.Pattern[str]
    replacement: str


@dataclass(slots=True)
class RedactionStats:
    """Redaction hit counts by rule."""

    total_hits: int = 0
    hits_by_rule: dict[str, int] = field(default_factory=dict)

    def add(self, rule_name: str, count: int) -> None:
        """Record hits for a rule."""
        if count <= 0:
            return
        self.total_hits += count
        self.hits_by_rule[rule_name] = (
            self.hits_by_rule.get(rule_name, 0) + count
        )

    def merge(self, other: RedactionStats) -> None:
        """Fold another stats object into this one."""
        self.total_hits += other.total_hits
        for k, v in other.hits_by_rule.items():
            self.hits_by_rule[k] = self.hits_by_rule.get(k, 0) + v


def _default_rules() -> list[RedactionRule]:
    return [
        RedactionRule(
            name="PEM_PRIVATE_KEY",
            pattern=re.compile(
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
                r"[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
            ),
            replacement="[REDACTED:PEM_PRIVATE_KEY]",
        ),
        RedactionRule(
            name="ANTHROPIC_KEY",
            pattern=re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
            replacement="[REDACTED:ANTHROPIC_KEY]",
        ),
        RedactionRule(
            name="OPENAI_KEY",
            pattern=re.compile(
                r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b"
            ),
            replacement="[REDACTED:OPENAI_KEY]",
        ),
        RedactionRule(
            name="GITHUB_TOKEN",
            pattern=re.compile(
                r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"
            ),
            replacement="[REDACTED:GITHUB_TOKEN]",
        ),
        RedactionRule(
            name="AWS_ACCESS_KEY",
            pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
            replacement="[REDACTED:AWS_ACCESS_KEY]",
        ),
        RedactionRule(
            name="GCP_API_KEY",
            pattern=re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
            replacement="[REDACTED:GCP_API_KEY]",
        ),
        RedactionRule(
            name="SLACK_TOKEN",
            pattern=re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
            replacement="[REDACTED:SLACK_TOKEN]",
        ),
        RedactionRule(
            name="HUGGINGFACE_TOKEN",
            pattern=re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
            replacement="[REDACTED:HUGGINGFACE_TOKEN]",
        ),
        RedactionRule(
            name="STRIPE_KEY",
            pattern=re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}\b"),
            replacement="[REDACTED:STRIPE_KEY]",
        ),
        RedactionRule(
            name="JWT",
            pattern=re.compile(
                r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
            ),
            replacement="[REDACTED:JWT]",
        ),
        RedactionRule(
            name="AUTH_HEADER",
            pattern=re.compile(
                r"(?i)(Authorization\s*:\s*(?:Bearer|Basic)\s+)([A-Za-z0-9._~+/=-]{12,})"
            ),
            replacement=r"\1[REDACTED:AUTH_HEADER]",
        ),
        RedactionRule(
            name="DB_URI_CREDENTIALS",
            pattern=re.compile(
                r"\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp)://[^:/@\s]+:)([^@\s]+)(@)"
            ),
            replacement=r"\1[REDACTED:DB_PASSWORD]\3",
        ),
        RedactionRule(
            name="JSON_SECRET",
            pattern=re.compile(
                r'(?i)("(?:[a-z0-9_-]*'
                r"(?:api[_-]?key|secret[_-]?key|"
                r"(?:access|auth|refresh|id|session|user|csrf)[_-]?token|"
                r"private[_-]?key|client[_-]?secret|password|passwd|pwd)"
                r'|token|secret)"\s*:\s*)'
                r'(?:"(?!\[REDACTED:[A-Z0-9_]+\]")(?:\\.|[^"\\])+"'
                r"|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?=[\s,}\]]|$))"
            ),
            replacement=r'\1"[REDACTED:JSON_SECRET]"',
        ),
        RedactionRule(
            name="ENV_SECRET",
            pattern=re.compile(
                r"(?i)(\b[A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|CLIENT_SECRET|PASSWORD)\b\s*[:=]\s*['\"]?)(?!\[REDACTED:)([^\s'\"`]{12,})(['\"]?)"
            ),
            replacement=r"\1[REDACTED:ENV_SECRET]\3",
        ),
    ]


class Redactor:
    """Applies built-in and custom secret redaction rules."""

    def __init__(
        self, enabled: bool = True, extra_patterns: list[str] | None = None
    ) -> None:
        """Build a redactor with default and custom rules."""
        self.enabled = enabled
        self.rules: list[RedactionRule] = _default_rules()
        for idx, pat in enumerate(extra_patterns or [], start=1):
            self.rules.append(
                RedactionRule(
                    name=f"CUSTOM_{idx}",
                    pattern=re.compile(pat),
                    replacement="[REDACTED:CUSTOM]",
                )
            )

    def redact_text(
        self, text: str | None
    ) -> tuple[str | None, RedactionStats]:
        """Redact secrets from text and count hits."""
        stats = RedactionStats()
        if not self.enabled or not text:
            return text, stats
        current = text
        for rule in self.rules:
            current, count = rule.pattern.subn(rule.replacement, current)
            if count:
                stats.add(rule.name, count)
        return current, stats

    def redact_session(self, session: SessionRecord) -> RedactionStats:
        """Redact secrets across a session in place."""
        total = RedactionStats()
        if not self.enabled:
            return total

        if session.title:
            session.title, st = self.redact_text(session.title)
            total.merge(st)

        redacted_summaries: list[str] = []
        for s in session.agf_summaries:
            rs, st = self.redact_text(s)
            total.merge(st)
            if rs is not None:
                redacted_summaries.append(rs)
        session.agf_summaries = redacted_summaries

        for turn in session.turns:
            turn_stats = RedactionStats()
            new_text, st = self.redact_text(turn.text)
            turn.text = new_text or ""
            turn_stats.merge(st)

            if turn.thinking:
                turn.thinking, st = self.redact_text(turn.thinking)
                turn_stats.merge(st)

            for tc in turn.tool_calls:
                if tc.target:
                    tc.target, st = self.redact_text(tc.target)
                    turn_stats.merge(st)
                if tc.output_preview:
                    tc.output_preview, st = self.redact_text(tc.output_preview)
                    turn_stats.merge(st)

            turn.redaction_count += turn_stats.total_hits
            total.merge(turn_stats)

        session.redaction_count += total.total_hits
        return total

    def redact_artifact(self, artifact: ArtifactRecord) -> RedactionStats:
        """Redact secrets across an artifact in place."""
        total = RedactionStats()
        if not self.enabled:
            return total

        if artifact.title:
            artifact.title, st = self.redact_text(artifact.title)
            total.merge(st)
        if artifact.summary:
            artifact.summary, st = self.redact_text(artifact.summary)
            total.merge(st)
        new_content, st = self.redact_text(artifact.content)
        artifact.content = new_content or ""
        total.merge(st)
        artifact.redaction_count += total.total_hits
        return total
