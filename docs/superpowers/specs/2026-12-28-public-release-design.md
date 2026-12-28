# Preparing Research Agent 101 for public use

The release should preserve the project's history, remove the work email, make reuse terms clear and let users choose who receives their web queries.

## Approaches

The owner chose to rewrite history. A fresh repository would lose the public commit trail. Editing only the latest version would leave the address in earlier files and commit identities. Rewriting preserves the sequence but changes affected commit IDs and requires collaborators to resync. The owner selected MIT for licensing.

## Proposed changes

- Keep a private recovery copy outside the repository. Preserve uncommitted edits locally and publish only the generic example. Remove the email field from every historical package manifest and use the existing GitHub noreply identity for affected authors, committers and new commits. Use a repository-local identity for future commits.
- Add the MIT license with Sughosh Divanji as copyright holder, declare it in package metadata and link it from the README.
- Remove certificate verification bypasses from configuration, clients, examples and evaluation. Reject attempts to disable verification. Document trusted CA bundles for proxies. Require HTTPS for configurable search endpoints. Citation links are data and may retain their original schemes.
- Enable Tavily only with a configured key. Enable SearXNG only with an explicit HTTPS URL, with no built-in endpoint. When both are configured, use SearXNG if Tavily fails or returns nothing. Without either, skip web search and continue with arXiv. Document which queries go to external services, including Anthropic and arXiv. Leave optional settings commented out in the example environment file.

## Verification and release

Test provider combinations, empty results, failures, invalid URLs, TLS settings and academic research without web search using mocked network calls. Run the full suite and check package metadata. Scan all proposed public commits, messages and file trees for the address and likely credentials. Confirm the local edits survived and are absent from the public diff.

Check remote branches and tags before updating main. Use an explicit force-with-lease against the verified original remote tip and stop if it has changed. Verify the updated remote history. Existing clones and cached references may retain old objects. Keep repository visibility unchanged for a separate publication decision.
