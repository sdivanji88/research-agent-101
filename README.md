# Research Agent 101

A multi-agent research system built with Anthropic's Claude API. This project demonstrates how to build a clean, maintainable multi-agent system following principles from *A Philosophy of Software Design*.

## Overview

Research Agent 101 is a Python-based framework for building intelligent research agents that can work collaboratively to solve complex tasks. The system emphasizes:

- **Low complexity design** - Deep modules with simple interfaces
- **Information hiding** - Implementation details abstracted away from users
- **Strategic programming** - Quality and maintainability over rapid delivery
- **Modular architecture** - Specialized agents coordinated by an orchestrator

## Features

- 🤖 **Multi-agent system** - Multiple specialized agents working together
- 🔧 **Tool integration** - Extensible tool system for agent capabilities
- 🎯 **Task orchestration** - Intelligent coordination of agent workflows
- 📝 **Type-safe** - Full type hints with strict mypy checking
- ⚡ **Modern Python** - Built with Python 3.10+ and async/await
- 🧪 **Well-tested** - Comprehensive test coverage with pytest

## Quick Start

### Prerequisites

- Python 3.10 or higher
- [UV package manager](https://github.com/astral-sh/uv) (recommended) or pip
- Anthropic API key

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/sdivanji88/research-agent-101.git
cd research-agent-101
```

2. **Install UV** (if not already installed)

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

3. **Install dependencies**

```bash
uv sync
```

4. **Set up environment variables**

```bash
cp .env.example .env
```

Edit `.env` and add your Anthropic API key:

```bash
ANTHROPIC_API_KEY=your_api_key_here
```

### Where your research goes

The examples send prompts and source material to Anthropic and search queries to
arXiv. Web search is off by default. To enable it, set one or both of these
values in your local `.env` file.

- `TAVILY_API_KEY` sends web queries to Tavily.
- `SEARXNG_URL` sends queries to the HTTPS SearXNG instance you choose.
  Use its base URL, without `/search`, and ensure it supports JSON responses.
  The instance can log queries and forward them to other search engines.

With both configured, SearXNG receives a query only if Tavily fails or returns
no results. When using Python directly, pass `tavily_api_key` and/or
`searxng_url` to `ResearchOrchestrator`. Research questions and queries can
also appear in local logs. Keep sensitive material out of shared examples.

TLS certificate verification is mandatory. Remove any old `VERIFY_SSL=false`
setting. For a trusted proxy, export `SSL_CERT_FILE` (HTTPX) and
`REQUESTS_CA_BUNDLE` (Requests) in your shell before starting Python.
Point both at a PEM bundle containing the trusted roots you need.
An `ANTHROPIC_BASE_URL` override must use HTTPS.

### Running Your First Agent

```python
# examples/simple_agent.py
from research_agent_101.utils import Config

# Load configuration from .env
config = Config()

# Your agent code here
print(f"Using model: {config.default_model}")
```

Run the example:

```bash
uv run python examples/simple_research.py
```

## Project Structure

```
research-agent-101/
├── src/research_agent_101/
│   ├── agents/          # Individual agent implementations
│   ├── orchestrator/    # Multi-agent coordination logic
│   ├── tools/          # Tools that agents can use
│   └── utils/          # Configuration and shared utilities
├── tests/              # Test suite mirroring src/ structure
├── examples/           # Example scripts and demonstrations
├── .env.example        # Environment variable template
├── pyproject.toml      # Project configuration and dependencies
├── CLAUDE.md           # Guidelines for AI-assisted development
└── README.md           # This file
```

## Development

### Running Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=src/research_agent_101

# Run specific test file
uv run pytest tests/test_config.py
```

### Code Quality

```bash
# Format code
uv run ruff format .

# Lint code
uv run ruff check .

# Type checking
uv run mypy src/
```

### Adding Dependencies

```bash
# Add a runtime dependency
uv add <package-name>

# Add a development dependency
uv add --dev <package-name>
```

## Architecture

This project follows a **deep module** design philosophy:

- **Agents** - Specialized components with narrow, well-defined roles
- **Orchestrator** - Coordinates multiple agents to solve complex tasks
- **Tools** - Reusable capabilities that agents can leverage
- **Utils** - Configuration and shared utilities with minimal interfaces

Each module hides its complexity behind simple interfaces, making the system easy to understand and extend.

## Design Philosophy

This project follows principles from John Ousterhout's *A Philosophy of Software Design*:

1. **Minimize complexity** - The primary goal is reducing cognitive load
2. **Deep modules** - Powerful functionality through simple interfaces
3. **Information hiding** - Hide implementation details from users
4. **Define errors out of existence** - Design away error conditions when possible
5. **Pull complexity downwards** - Handle complexity internally, not in callers

See [CLAUDE.md](./CLAUDE.md) for detailed development guidelines.

## Configuration

Configuration is managed through environment variables and Pydantic settings:

| Variable | Description | Default |
|----------|-------------|---------|
| `ANTHROPIC_API_KEY` | Your Anthropic API key | **Required** |
| `DEFAULT_MODEL` | Claude model to use | `claude-3-5-sonnet-20241022` |
| `MAX_TOKENS` | Maximum tokens per request | `4096` |
| `TEMPERATURE` | Model temperature (0.0-1.0) | `0.7` |
| `MAX_ITERATIONS` | Max agent iterations | `10` |
| `TIMEOUT_SECONDS` | Request timeout | `300` |

## Contributing

Contributions are welcome! When contributing:

1. Follow the design philosophy outlined in [CLAUDE.md](./CLAUDE.md)
2. Write tests for new functionality
3. Ensure type hints are complete
4. Run linting and type checking before submitting
5. Use comment-first development for new modules

### Development Workflow

1. Create a feature branch
2. Write interface comments before implementing
3. Implement with focus on simplicity
4. Add comprehensive tests
5. Run quality checks: `uv run ruff check . && uv run mypy src/ && uv run pytest`
6. Submit a pull request

## License

Licensed under the [MIT License](LICENSE).

## Acknowledgments

- Built with [Anthropic's Claude API](https://www.anthropic.com/api)
- Design principles from *A Philosophy of Software Design* by John Ousterhout
- Package management by [UV](https://github.com/astral-sh/uv)

## Support

For questions or issues, please [open an issue](https://github.com/sdivanji88/research-agent-101/issues) on GitHub.
