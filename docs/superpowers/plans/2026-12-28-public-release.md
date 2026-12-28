# Public Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prepare the existing repository for publication with MIT licensing, verified TLS, explicit web search and sanitized history.

**Architecture:** Config and direct callers share endpoint validation. The orchestrator skips disabled web research while the search tool owns provider fallback. Git history is rebuilt locally and verified before replacing remote main.

**Tech Stack:** Python 3.10+, Pydantic Settings, HTTPX, Anthropic, Tavily, pytest, uv and Git.

**Spec:** [Approved design](../specs/2026-12-28-public-release-design.md)

## Global Constraints

- Preserve the private edit in examples/simple_research.py outside every commit.
- Keep visibility unchanged. Never push backup refs or overwrite concurrent remote work.
- Use the existing GitHub noreply identity and mock external calls in tests.

## Review Focus

- Legacy VERIFY_SSL=false must fail clearly.
- Direct tool construction must reject insecure endpoints.
- Blank provider settings must leave web search disabled.
- Empty Tavily results must respect the same consent as errors.
- A changed remote tip must stop publication.

---

### Task 1 — Protect local work and sanitize identity

**Files:** pyproject.toml across main, local Git configuration and private backup outside the checkout.

**Interfaces:** Input is the original remote main and local design commit. Output is a clean local main with the original sequence.

- [ ] Record the remote SHA with `git ls-remote --heads --tags origin`. Verify a private Git bundle and save the unstaged example patch with restricted permissions. Compare its checksum after each Git operation.
- [ ] Confirm the address appears in two historical manifests and two commit identities. Set local user.email from the root commit's author email.
- [ ] Rebuild descendants in an isolated clone, removing the manifest email and replacing matching author and committer emails. Preserve timestamps, messages, names and parent order.
- [ ] Compare each tree with its original allowing only the manifest edit. Advance local main with the verified commits while preserving the unstaged patch. Check `git log main --format='%ae %ce'` and all historical manifests for zero work addresses.

### Task 2 — Verified clients and explicit search

**Files:** src/research_agent_101/{utils/config,tools/web_search,orchestrator/research_orchestrator}.py, examples/{simple_research,research_ageing,evaluate_system}.py, tests/{test_config,test_web_search,test_orchestrator}.py, .env.example, README.md and CLAUDE.md.

**Interfaces:** Config.searxng_url reads SEARXNG_URL. ResearchOrchestrator accepts keyword searxng_url: str | None = None and passes it to the existing WebSearchTool(searchxng_url=...) keyword. WebSearchTool.enabled returns bool.

- [ ] Replace tests expecting insecure clients and implicit fallback. Add these assertions to isolated tests with mocked clients.

```python
# test_legacy_tls_disabled
with pytest.raises(ValidationError):
    Config(ANTHROPIC_API_KEY="test", VERIFY_SSL="false")
# test_direct_http_rejected
with pytest.raises(ValueError):
    WebSearchTool(searchxng_url="http://example.org")
# test_blank_providers
assert not WebSearchTool(tavily_api_key=" ", searchxng_url=" ").enabled
# test_no_implicit_fallback, parameterized for Tavily errors and empty results
assert await tool.search("test") == []
fallback.assert_not_awaited()
# test_academic_only, after calling _execute_research
web.execute.assert_not_awaited()
arxiv.execute.assert_awaited_once()
```

- [ ] Run `uv run --locked pytest tests/test_{config,web_search,orchestrator}.py -q` and confirm new cases fail. Give existing opt-in fallback tests explicit HTTPS endpoints.
- [ ] Normalize blank settings, validate HTTPS with a host, reject disabled verification, remove custom unverified clients and close owned clients. Guard both web dispatch and fallback. Keep Tavily first when configured.
- [ ] Pass settings through all examples, staging only generic example changes. Comment out optional settings and document data recipients, CA trust and fallback behavior.
- [ ] Repeat focused tests expecting all green. Inspect staged changes and commit with `git commit -m "Require verified TLS and explicit web providers"`.

### Task 3 — License and release verification

**Files:** LICENSE, README.md, pyproject.toml and built wheel metadata.

**Interfaces:** MIT license with Sughosh Divanji as holder. Verified main is the sole push source.

- [ ] Check that `test -f LICENSE` initially fails. Add standard MIT text, README link and project license expression. Run `uv build` and inspect wheel for MIT metadata, bundled license and no author email. Commit only licensing changes.
- [ ] Run `uv run --locked pytest -q` expecting zero failures. Review the generic example in HEAD, compare the private patch and scan all main trees and commit messages for likely credentials and work addresses.
- [ ] Compare live remote main to the recorded SHA. Stop on mismatch. Dry-run then execute `git push --force-with-lease=refs/heads/main:$original origin main:refs/heads/main` with the recorded SHA. Verify remote main equals local HEAD and no extra branches or tags were published.
