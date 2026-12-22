---
name: security-analyze
description: >-
  Runs a standalone two-pass SAST and privacy audit (Reconnaissance then
  Investigation) on local code changes or pull requests to trace untrusted
  sources to sensitive sinks. Use when auditing checkpoint loading,
  deserialization, subprocess calls, CLI inputs, or dependency changes for
  security issues.
---

# Security Analysis (Two-Pass SAST)

> **Repository notice:** Follow [AGENTS.md](../../../AGENTS.md). This is a standalone port of the Two-Pass SAST workflow from `gemini-cli-extensions/security` (`commands/security/analyze.toml`). The upstream extension's Node MCP server (`securityServer`), `osv-scanner` binary, and MCP-coupled `dependency-manager`/`poc`/`security-patcher` skills are **not** bundled here.

Conduct a two-pass taint and privacy audit (**Reconnaissance**, then **Investigation**) over the current diff or selected files.

## Scope

- Local branch diff: `git diff -U5 --merge-base origin/main`.
- Pull request diff (read-only): `gh pr diff <PR>`.
- High-priority checks in this Python ML repo:
  - Checkpoint deserialization (`torch.load` without `weights_only=True`, unsafe `pickle` / `allow_pickle=True` in NumPy).
  - Path traversal or symlink writes in checkpoint/recovery/evaluation output paths.
  - `subprocess` / shell execution and unvalidated CLI arguments.
  - Dependency changes in `pyproject.toml` / `uv.lock` (note: automated `osv-scanner` is not bundled in this repo).
  - Hardcoded secrets, tokens, or PII written to logs/manifests/TensorBoard.

## Two-Pass Workflow

1. **Planning**: Identify target files (from diff or user request). Track findings in a scratch file outside git (or under `.gemini_security/` temporarily, cleaning up scratch files after reporting).
2. **Pass 1 — Reconnaissance**: Scan each file completely to flag every potential untrusted **Source** (CLI args, env vars, loaded checkpoints/files, external HTTP/archive data) and sensitive **Sink** (deserialization, filesystem write, subprocess, eval/exec, log output). Record `- [ ] Investigate <variable/call> at <file>:<line>` without deep-tracing yet.
3. **Pass 2 — Investigation**: Trace each flagged Source to its Sink across functions, checking validation/sanitization/bounds. Record only demonstrable vulnerabilities with exact file path and line numbers verified directly against the file.
4. **Review & Report**: Critically eliminate false positives (check reachability, threat model, existing guards). Report severity (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), exact line numbers, impact, and minimal remediation.
5. **Follow-up**: Ask the user which confirmed findings (if any) to patch or add regression tests for. Do not auto-commit fixes or publish findings externally without explicit user request.

If no vulnerabilities are confirmed, state clearly that the scoped audit found no confirmed issues and list any unverified areas (e.g., no `osv-scanner` binary available for CVE scanning).

---

Apache License 2.0. Source: `gemini-cli-extensions/security` (`commands/security/analyze.toml`). See [LICENSE](./LICENSE).
