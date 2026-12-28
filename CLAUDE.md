# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A multi-agent research system built with Anthropic's Claude API. This project follows a strategic programming approach, prioritizing clean design and low complexity over rapid feature delivery.

## Development Setup

This project uses **UV** as the package manager.

```bash
# Install dependencies
uv sync

# Add a new dependency
uv add <package-name>

# Add a development dependency
uv add --dev <package-name>

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src/research_agent_101

# Type checking
uv run mypy src/

# Linting and formatting
uv run ruff check .
uv run ruff format .

# Run a Python script
uv run python <script.py>
```

## Project Structure

```
src/research_agent_101/
├── agents/           # Individual agent implementations
│   ├── base_agent.py          # Base class for all agents
│   ├── planner_agent.py       # Creates research plans from user queries
│   ├── web_search_agent.py    # Performs web searches using Tavily API
│   ├── arxiv_agent.py         # Searches academic papers on ArXiv
│   ├── summarizer_agent.py    # Synthesizes information from multiple sources
│   ├── editor_agent.py        # Reviews and provides feedback on drafts
│   └── citation_manager.py    # Manages citations and source tracking
├── orchestrator/     # Multi-agent coordination and workflow management
│   └── research_orchestrator.py  # Coordinates agents to execute research tasks
├── tools/           # Tools that agents can use
│   ├── web_search.py          # Tavily web search integration
│   ├── arxiv_search.py        # ArXiv API integration
│   └── reflection.py          # Self-reflection and quality assessment
├── utils/           # Configuration, logging, and shared utilities
│   └── config.py              # Pydantic-based configuration management
└── models.py        # Core data models (AgentTask, AgentResult, Source, etc.)

tests/               # Test files mirroring src/ structure
examples/            # Example usage scripts and demonstrations
├── simple_research.py         # Basic research workflow example
├── research_ageing.py         # Domain-specific research example
└── evaluate_system.py         # System evaluation script
```

## Key Technologies & Dependencies

### External APIs
- **Anthropic Claude API** - Powers all agent reasoning and natural language processing
- **Tavily Search API** - Provides web search capabilities for the WebSearch agent
- **ArXiv API** - Academic paper search and retrieval via the `arxiv` Python library

### Core Libraries
- **Pydantic** - Type-safe configuration and data models with validation
- **httpx** - Async HTTP client for API requests
- **python-dotenv** - Environment variable management

### Development Tools
- **pytest** + **pytest-asyncio** - Async-aware testing framework
- **mypy** - Static type checking (strict mode enabled)
- **ruff** - Fast Python linter and formatter (replaces Black + isort + flake8)

### Environment Variables
Configure in `.env` file (see `.env.example` for template):

**Required:**
```bash
ANTHROPIC_API_KEY=your_key_here  # Required for all agents
# TAVILY_API_KEY=             # Optional web search
# SEARXNG_URL=https://search.example  # Optional fallback or standalone search
```

**Optional (with defaults):**
```bash
DEFAULT_MODEL=claude-3-5-sonnet-20241022  # Claude model to use
MAX_TOKENS=4096                            # Maximum tokens per API request
TEMPERATURE=0.7                            # Model temperature (0.0-1.0)
MAX_ITERATIONS=10                          # Maximum agent iterations
TIMEOUT_SECONDS=300                        # API request timeout
# TLS certificate verification is mandatory.
```

## Architecture Philosophy

This codebase follows principles from John Ousterhout's *A Philosophy of Software Design*. The central goal is **complexity reduction**.

### 1. Prioritize Complexity Management

**Primary directive:** Reduce cognitive load for future developers.

- **Cognitive Load:** Minimize what a developer needs to know to complete a task
- **Change Amplification:** Reduce how many places must be modified for a single change

**When coding:**
- If a change requires modifications in multiple unrelated files, there is likely an **information leak**
- Consolidate related knowledge into a single module

### 2. Strategic Programming Over Tactical Programming

Do not prioritize speed of delivery over code quality.

- Allocate ~10-20% of effort to improving design
- Do not just "make it work"; make it **clean**
- Avoid being a "tactical tornado" who moves fast but leaves complexity behind

### 3. Build Deep Modules

Design modules that are **deep** rather than **shallow**.

- **Deep Modules:** Powerful functionality through a simple, narrow interface
  - Example: A file I/O module that hides complexity of buffering, error handling, and OS differences
- **Shallow Modules:** Complex interfaces for minimal internal logic (anti-pattern)

**Rule:** If a module's interface is nearly as complex as its implementation, it isn't providing enough abstraction.

### 4. Information Hiding vs. Information Leakage

The most important technique for achieving deep modules is **information hiding**.

- **Information Hiding:** Design modules so internal details are invisible to users
- **Information Leakage:** When a design decision is reflected in multiple modules (anti-pattern)

**When coding:**
- If changing one class requires changing another, identify and fix the leak
- Hide data structures, algorithms, and implementation details behind clean interfaces
- Do not expose internal complexity to callers

### 5. Define Errors Out of Existence

Exception handling is a major source of complexity.

**Prefer:** Define method behavior to eliminate the error condition
**Avoid:** Throwing exceptions for every edge case

**Example:**
- ❌ Bad: `delete_range()` throws an error if the range doesn't exist
- ✅ Good: Define `delete_range()` as "ensure this range does not exist" (if already gone, success)

### 6. Pull Complexity Downwards

When faced with where to handle complexity: push it into the module, not to callers.

**Rule:** Better for one module to be slightly more complex internally than for ten callers to handle that complexity.

**When coding:**
- Do not export complexity to callers
- Handle edge cases, defaults, and configuration internally when possible
- Make the common case trivially easy; hide the complex cases

### 7. Naming and Comments

#### Naming
- Names should be **intuitive** and **precise**
- If a name needs a comment to explain it, the name is poor
- Use consistent terminology across the codebase

#### Comments: Focus on the "Unknowns"

Comments document what is **not obvious** from the code.

**Do not:**
- Repeat the code (`i += 1  # Increment i` is useless)
- Describe mechanics obvious from reading the code

**Do:**
- Explain **intent** (the "why")
- Describe **results** and **side effects**
- Document **design decisions** and trade-offs
- Note **preconditions** and **constraints** (e.g., "input must be sorted", "not thread-safe")

#### Interface Comments

Write from the perspective of the **user** of the module.

- Describe high-level behavior, arguments, and return values
- Mention side effects and preconditions
- If a user must read implementation code to understand usage, the interface comment has failed

#### Document the "Why"

Code shows **what** the system does; comments should explain **why** it was built that way.

- Explain rationale behind non-obvious design choices
- Document trade-offs and algorithmic choices
- If using a workaround for a third-party bug, explain why so it isn't "cleaned up" later

#### Comment-First Development

Write comments **before** code as a design tool.

**Workflow:**
1. Write the interface comment for a method before implementing it
2. If the comment is difficult to write or feels wordy, the design is likely **shallow** or poorly structured
3. Use this as feedback to simplify the design before committing to implementation

#### Cross-Module Documentation

For design decisions affecting multiple files:
- Create central "design notes" documentation
- Document in the primary entry point
- Do not scatter fragments of the same explanation across multiple files

### 8. Comparison: Good vs. Bad Comments

| Feature | Bad Comment (Redundant) | Good Comment (Informative) |
|---------|-------------------------|---------------------------|
| **Focus** | Explains what the code does | Explains intent or constraints |
| **Clarity** | Uses same words as function name | Adds information not in signature |
| **Depth** | Shallow; describes the "how" | Deep; describes the "why" or "what if" |

## Core Data Models

The system uses **hybrid data models** that combine structured metadata with natural language content. This design provides type safety for programmatic operations while preserving the flexibility of LLM-based communication.

### Primary Models (defined in `models.py`)

#### `AgentTask`
Represents work to be done by an agent. Contains:
- `task_id`: Unique identifier
- `agent_type`: Which agent should handle this (enum-based for safety)
- `description`: Natural language task description
- `context`: Structured context from previous steps
- `max_results`: Constraint on result size

**Design rationale:** Simple interface hides task routing complexity. Agents receive clear instructions without needing to understand the full workflow.

#### `AgentResult`
Result returned after task execution. Contains:
- `status`: TaskStatus enum (PENDING, IN_PROGRESS, COMPLETED, FAILED)
- `content`: Natural language markdown result
- `sources`: List of Source objects with citations
- `metadata`: Extensible dict for agent-specific data
- `error`: Optional error message

**Design rationale:** Hybrid format allows orchestrator to route based on status while preserving rich natural language output for downstream consumption.

#### `Source`
Represents a citation (web page, paper, etc.):
- `title`, `url`, `authors`, `publication_date`
- `source_type`: "web", "arxiv", "pdf", etc.
- `relevance_score`: Optional 0.0-1.0 relevance metric
- `to_citation(style)`: Generates formatted citations

**Design rationale:** Hides complexity of different source types behind unified interface. Citation formatting logic pulled into the model rather than scattered across callers.

#### `ResearchPlan`
Structured research plan created by Planner agent:
- `queries`: List of search queries to execute
- `focus_areas`: Key topics to emphasize
- `constraints`: Date ranges, source types, etc.
- `reasoning`: Chain-of-thought explanation

**Design rationale:** Separates "what to research" (Planner's job) from "how to execute" (Orchestrator's job). Single responsibility principle.

#### `EditorFeedback`
Quality assessment from Editor agent:
- `approved`: Boolean pass/fail decision
- `critique`: Detailed natural language feedback
- `missing_topics`: Gaps to address
- `refinement_suggestions`: Specific improvements
- `confidence`: 0.0-1.0 confidence score

**Design rationale:** Structured enough for orchestrator to make programmatic decisions (re-research if not approved), while preserving detailed feedback for improvement.

### Enums for Type Safety

- **`AgentType`**: PLANNER, WEB_SEARCH, ARXIV, SUMMARIZER, EDITOR
  - Prevents routing errors from typos
- **`TaskStatus`**: PENDING, IN_PROGRESS, COMPLETED, FAILED
  - Deliberately omits "CANCELLED" - we define cancellation out of existence

## Agent Workflow

The system follows a **plan-execute-refine** workflow orchestrated by the `ResearchOrchestrator`:

### 1. Planning Phase
**Planner Agent** receives user query and creates a `ResearchPlan`:
- Generates targeted search queries
- Identifies key focus areas
- Sets constraints (date ranges, source types)
- Documents reasoning chain

### 2. Research Phase
**Orchestrator** distributes work to specialist agents:
- **WebSearch Agent**: Searches via configured Tavily or SearXNG providers, returns ranked results with relevance scores
- **ArXiv Agent**: Queries academic papers, extracts metadata and abstracts
- **Citation Manager**: Tracks sources, deduplicates, generates formatted citations

All agents return `AgentResult` objects with structured metadata + natural language content.

### 3. Synthesis Phase
**Summarizer Agent**:
- Receives all research results via `context` dict in AgentTask
- Synthesizes information into coherent narrative
- Maintains citations to sources
- Produces markdown-formatted draft

### 4. Review Phase
**Editor Agent**:
- Evaluates draft quality and completeness
- Returns `EditorFeedback` with approval decision
- If not approved: identifies missing topics, suggests refinements
- Orchestrator can trigger additional research based on feedback

### 5. Iteration
- System can loop back to research phase based on editor feedback
- `MAX_ITERATIONS` config prevents infinite loops
- Each iteration refines the output based on structured feedback

**Design principle**: Each agent has a narrow, well-defined role. Complexity of coordination is hidden in the orchestrator, not exposed to individual agents or callers.

## System Evaluation

The project includes a comprehensive **LLM-as-judge evaluation framework** in `examples/evaluate_system.py` to assess system quality.

### Running Evaluations

```bash
# Run full system evaluation
uv run python examples/evaluate_system.py

# Results are generated in:
# - evaluation_report.md      # Human-readable detailed report
# - evaluation_data.json       # Machine-readable raw data
# - EVALUATION_SUMMARY.md      # Comprehensive analysis
# - EVALUATION_QUICKSTART.md   # Quick reference and action items
```

### Evaluation Metrics

**Quantitative Metrics:**
- **Execution time** - End-to-end research time per query
- **Source count** - Number of sources retrieved
- **Authoritative source %** - Percentage from trusted domains (.edu, .gov, major publishers)
- **ArXiv recency** - Percentage of papers from last 2 years
- **Deduplication rate** - How effectively duplicate sources are consolidated

**Qualitative Metrics (LLM-as-Judge):**
- **Synthesis quality** (1-5 scale across 5 dimensions):
  - Accuracy: Correctness of information
  - Completeness: Coverage of key topics
  - Coherence: Logical flow and organization
  - Relevance: Alignment with query intent
  - Source usage: Citation quality and integration

**Quality Thresholds:**
- Synthesis quality: ≥4.0 average, no dimension <3.5
- Authoritative sources: ≥50%
- ArXiv recency: ≥40% (for active research fields)

### Why Evaluation-First?

This aligns with **strategic programming**:
- Objective quality assessment prevents tactical "ship it and see" mentality
- Automated evaluation enables confident refactoring
- Metrics guide architectural decisions with data rather than intuition
- LLM-as-judge provides sophisticated assessment of subjective quality

**Design note:** Evaluation is a first-class concern, not an afterthought. The system includes evaluation tooling from the start to ensure quality gates are enforced throughout development.

## Code Quality Standards

- **Line length:** 100 characters (configured in Ruff)
- **Type hints:** Required (enforced by mypy strict mode)
- **Testing:** All new modules require corresponding tests
- **Async:** Use `async`/`await` for I/O operations with the Anthropic API

## Design Principles Summary

> **Core Directive:** "Minimize the amount of information a developer must have in their head at any given time to understand the system."

When writing code in this repository:
1. Hide complexity, don't export it
2. Build deep modules with simple interfaces
3. Eliminate errors through design, not exception handling
4. Write comments that explain "why", not "what"
5. Use comment-first development for better module design
6. Consolidate knowledge; avoid information leakage
7. Strategic programming: invest in design quality
