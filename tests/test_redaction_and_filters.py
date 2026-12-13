"""Tests for secret redaction, project path filtering, and sensitive auth-file denylist."""

from __future__ import annotations

from session_rag.config import FilterConfig
from session_rag.filters import (
    is_sensitive_filename,
    normalize_workspace_path,
    project_allowed,
)
from session_rag.models import ProjectInfo
from session_rag.redaction import Redactor


def test_redactor_scrubs_all_major_secret_types() -> None:
    sample = "\n".join(
        [
            "OPENAI=sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            "ANTHROPIC=sk-ant-api03-abcdefghijklmnopqrstuvwxyz",
            "GH=ghp_1234567890abcdefghij1234567890",
            "AWS=AKIAIOSFODNN7EXAMPLE",
            "GCP=AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "DATABASE_URL=postgres://admin:supersecretpass@db.internal:5432/prod",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----",
            "MY_CUSTOM_TOKEN=custom_tok_987654321",
        ]
    )
    redactor = Redactor(enabled=True, extra_patterns=[r"custom_tok_[0-9]+"])
    out, stats = redactor.redact_text(sample)
    assert out is not None
    assert stats.total_hits >= 9
    for leaked in (
        "sk-proj-",
        "sk-ant-",
        "ghp_12345",
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyDa",
        "supersecretpass",
        "MIIEowIBAAKCAQEAtest",
        "custom_tok_987654321",
    ):
        assert leaked not in out
    assert "[REDACTED:PEM_PRIVATE_KEY]" in out
    assert "[REDACTED:ANTHROPIC_KEY]" in out
    assert "[REDACTED:DB_PASSWORD]" in out
    assert "[REDACTED:CUSTOM]" in out


def test_redactor_avoids_false_positives_on_normal_code() -> None:
    code = """
    def compute_hash(api_key_name: str, password_field: str = "pwd") -> str:
        # Normal identifiers and short strings should remain untouched
        return f"{api_key_name}:{password_field}"
    """
    redactor = Redactor(enabled=True)
    out, stats = redactor.redact_text(code)
    assert out == code
    assert stats.total_hits == 0


def test_sensitive_filename_denylist() -> None:
    assert is_sensitive_filename("/home/u/.codex/auth.json")
    assert is_sensitive_filename("/home/u/.config/muse/oauth_tokens.json")
    assert is_sensitive_filename("/home/u/.env.production")
    assert is_sensitive_filename("/home/u/server.pem")
    assert not is_sensitive_filename(
        "/home/u/.codex/sessions/2026/11/20/rollout-123.jsonl"
    )
    assert not is_sensitive_filename("/home/u/brain/abc/implementation_plan.md")


def test_project_filters_and_uri_normalization() -> None:
    assert (
        normalize_workspace_path("file:///home/ashlynn/projects/rag/")
        == "/home/ashlynn/projects/rag"
    )
    proj = ProjectInfo(
        project_slug="prosepal-monorepo",
        project_root="/home/ashlynn/projects/ProsePal/monorepo",
        project_name="monorepo",
    )
    assert project_allowed(proj, FilterConfig())
    assert project_allowed(
        proj, FilterConfig(include_projects=["*/ProsePal/*"])
    )
    assert not project_allowed(
        proj, FilterConfig(include_projects=["*/other/*"])
    )
    assert not project_allowed(
        proj, FilterConfig(exclude_projects=["prosepal-monorepo"])
    )
