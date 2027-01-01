# Cursor Instructions for Vatuta Personal AI Assistant

## Project Context

You are working on **Vatuta** (Virtual Assistant for Task Understanding, Tracking &
 Automation), a Personal AI Assistant built with LangChain and DSPy. This is a modern Python
 project with comprehensive development tooling and best practices.

## Key Technologies

- **LangChain**: For AI assistant functionality and conversation management
- **DSPy**: For prompting formalization
- **Poetry**: For dependency management
- **Pydantic**: For data validation and settings
- **pytest**: For testing
- **Just**: For task automation (replaces Make)
- **Ruff**: Fast Python linter and formatter (replaces flake8)
- **Spec-Kit**: For Specification-Driven Development (SDD / BDD-style specs and task tracking)
- **RTK**: Rust Token Killer CLI proxy for condensing command outputs and saving AI context tokens

## Agent Behavioral Rules

### 1. Poetry Wrapper Rule

**Crucial**: This is a Poetry-managed project.
You **MUST** always invoke Python tools (pytest, mypy, ruff, black, python scripts, etc.) using `poetry run`.

- **Incorrect**: `pytest tests/`
- **Correct**: `poetry run pytest tests/`
- **Incorrect**: `python src/script.py`
- **Correct**: `poetry run python src/script.py`

### 2. Documentation First Rule

**Crucial**: Documentation is a first-class citizen in this project.

- **Plans**: Your `implementation_plan.md` MUST include a section for documentation updates if you are modifying functionality.
- **Execution**: You MUST update the relevant documentation in `docs/` (e.g., `docs/integrations.md`, component docs)
*during* the execution phase, not as an afterthought.
- **Verification**: If documentation was not updated when functionality changed, the task is incomplete.
- **Quality**: Documentation is checked by **pydocstyle** (Google convention) and **markdownlint** (MD013 line
  length limit: **120** characters, configured in `.markdownlint.json`).

### 3. RTK Command Prefix (Recommended)

**Recommended**: When working with AI assistants, prefix terminal commands with `rtk` (if installed) to reduce LLM
token consumption: `rtk git status`, `rtk poetry run pytest`, `rtk poetry run mypy src`.

- RTK transparently condenses noisy command outputs while preserving exit codes and critical signals.
- In command chains, include the prefix on each command if RTK is available:
  `rtk git add . && rtk git commit -s -m "..."`.
- If raw output is strictly needed, run `rtk proxy <cmd>`.

### 4. Spec-Kit Workflow (Recommended)

**Recommended**: Feature design and implementation can follow the Spec-Kit methodology:

- Uses Specification-Driven Development (SDD / BDD-style user stories and acceptance criteria).
- Feature specifications, plans, and task breakdowns are defined under `.specify/`.
- Contributors and AI coding agents may use their agent/IDE-specific Spec-Kit skills or CLI workflow.

## Code Style Guidelines

### Python Standards

- Always use English for comments and documentation, even when my prompt is in Spanish
- Use **type hints** for all function parameters and return values, **mypy** used for validation
- Follow **PEP 8** style guidelines
- Use **f-strings** for string formatting
- Keep functions **small and focused** (max 20 lines)
- Use **descriptive names** for variables and functions
- Add **docstrings** for all public functions and classes

```python
# Standard library imports
import os
import sys
from typing import Optional, Dict, Any

# Third-party imports
from fastapi import FastAPI, HTTPException
from langchain import ChatOpenAI
from pydantic import BaseModel

# Local imports
from src.assistant import PersonalAssistant
from src.utils import get_settings
```

### Code Generation Formatting Rules

When generating or modifying code, always ensure:

1. **Import Ordering**: Use `isort` compatible ordering (standard library → third-party → local)
2. **Trailing Whitespace**: Remove all trailing whitespace from lines
3. **End of File**: Ensure files end with a single newline character
4. **Line Endings**: Use Unix-style line endings (LF, not CRLF)
5. **Mypy Compliance**: Write type-safe code that passes strict mypy checks

These rules prevent linting errors and ensure consistency across the codebase.

### Mypy Compliance Guidelines

This project uses strict mypy configuration. Always follow these rules:

1. **Type Hints Required**: Add type hints to all function parameters and return values

   ```python
   # Correct
   def process_data(items: list[str], count: int) -> dict[str, Any]:
       return {"items": items, "count": count}

   # Incorrect - missing type hints
   def process_data(items, count):
       return {"items": items, "count": count}
   ```

2. **Avoid `Any` When Possible**: Use specific types instead of `Any`

   ```python
   # Preferred
   def get_config() -> dict[str, str]:
       return {"key": "value"}

   # Avoid (unless truly necessary)
   def get_config() -> dict[str, Any]:
       return {"key": "value"}
   ```

3. **Use Pydantic Models Instead of Dicts**: When unpacking dictionaries, use Pydantic model instantiation

   ```python
   # Correct - Direct instantiation
   config = JiraConfig(
       url="https://jira.example.com",
       projects=["TEST"],
       id="jira-main"
   )

   # Incorrect - Dict unpacking (causes mypy errors)
   config_dict = {"url": "https://jira.example.com", "projects": ["TEST"], "id": "jira-main"}
   config = JiraConfig(**config_dict)
   ```

4. **Handle Optional Types Properly**: Check for None before accessing attributes

   ```python
   # Correct
   def get_name(user: Optional[User]) -> str:
       if user is None:
           return "Unknown"
       return user.name

   # Incorrect - mypy error: Item "None" has no attribute "name"
   def get_name(user: Optional[User]) -> str:
       return user.name
   ```

5. **Type Collections Properly**: Use modern type hints (Python 3.12+)

   ```python
   # Correct (Python 3.12+)
   from typing import Optional

   def process(items: list[str]) -> dict[str, int]:
       return {item: len(item) for item in items}

   # Avoid (old style)
   from typing import List, Dict

   def process(items: List[str]) -> Dict[str, int]:
       return {item: len(item) for item in items}
   ```

6. **Use `type: ignore` Comments Sparingly**: Only when absolutely necessary, with specific error codes

   ```python
   # Acceptable when needed
   data: dict[str, Any] = {"items": []}  # type: ignore[var-annotated]

   # Not acceptable - too broad
   data = get_external_data()  # type: ignore
   ```

### Error Handling Pattern

```python
try:
    result = some_operation()
    return {"success": True, "data": result}
except SpecificException as e:
    logger.error(f"Specific error: {e}")
    return {"success": False, "error": str(e)}
except Exception as e:
    logger.error(f"Unexpected error: {e}")
    return {"success": False, "error": "Internal server error"}
```

## Project Structure

### Main Directories

- `src/vatuta/` - Source code for the `vatuta` package (`src-layout`)
- `tests/` - Test suite (unit and integration tests)
- `scripts/` - Development and CI helper scripts (e.g., `audit_pep723.py` for PEP 723 dependency auditing)
- `config/` - Application configuration files
- `data/` - Local data storage and checkpoints
- `docs/` - Project documentation
- `logs/` - Application logs
- `.specify/` - Spec-Kit templates, scripts, workflows, and specifications (SDD/BDD)

### Core Modules

- `src/vatuta/sources/` - Data ingestion and connectors
  - `slack.py`, `jira_source.py`, `confluence.py` - Source implementations
  - `source.py` - Base classes and protocols
- `src/vatuta/rag/` - RAG and Retrieval logic
  - `qdrant_manager.py` - Document handling
  - `engine.py` - Retrieval engine
- `src/vatuta/models/` - Data models and configuration
  - `documents.py` - Document and chunk definitions
  - `config.py` - Configuration models
  - `source_config.py` - Lightweight source configuration models
- `src/vatuta/mcp/` - MCP client runtime (`docker_stdio` and `streamable_http`)
- `src/vatuta/policy/` - Policy validation engine, DSPy signatures, compiled prompts
- `src/vatuta/metrics/` - Observability and metrics
- `src/vatuta/utils/` - Shared utility functions (`paths.py`, `logging_config.py`, etc.)
- `src/vatuta/client/` - Client implementations (`vatuta`, `vatuta policy`, `vatuta skill`)

### Configuration Files

- `pyproject.toml` - Poetry configuration and dependencies
- `justfile` - Task automation commands
- `.envrc` - direnv configuration for automatic environment loading
- `env.example` - Environment variables template
- `.env` - Environment variables (not version controlled)
- `pyrefly.toml` - Pyrefly LSP configuration
- `.pre-commit-config.yaml` - Pre-commit hooks configuration
- `.secrets.baseline` - detect-secrets baseline file
- `.markdownlintignore` - Exclusions for markdown style validation
- `config/vatuta.yaml.example` - Vatuta configuration file example
- `config/vatuta.yaml` - Vatuta configuration file (not version controlled)
- `config/logging.yaml` - Logging configuration file

## Testing Guidelines

### Test Structure

- One test file per module (`test_*.py`)
- Use **descriptive test names**
- Test both **success and failure cases**
- **Mock external dependencies**
- Test **edge cases and error conditions**

### Test Example

```python
def test_assistant_chat_functionality(assistant):
    """Test basic chat functionality."""
    with patch.object(assistant.conversation_chain, 'predict', return_value="Test response"):
        response = assistant.chat("Hello")
        assert response == "Test response"
```

## Environment & Configuration

### Environment Variables

- Use `.env` files for local development
- Document all required environment variables in `env.example`
- Use **Pydantic Settings** for configuration management
- Validate configuration on startup

### Settings Pattern

```python
from pydantic import BaseSettings

class Settings(BaseSettings):
    openai_api_key: str
    database_url: Optional[str] = None
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
```

### Logging Rules & Standards

Always follow these logging rules across the entire `src/` package:

1. **Module-Level Logger**: Define `logger = logging.getLogger(__name__)` at the top of every module using logs.
2. **Lazy Formatting**: Always use lazy printf-style formatting (`logger.info("User %s started session", user_id)`),
   **NEVER f-strings** (`f"..."`), to avoid string formatting overhead when logs are disabled.
3. **No `print()` for Subsystem Logging**: Do not use raw `print()` statements in domain modules. Use `logger` methods
   (`info`, `debug`, `warning`, `error`, `exception`). Reserve Rich `console.print` exclusively for interactive CLI
   output in `src/client/`.
4. **Centralized Configuration**: Do NOT invoke `logging.basicConfig(...)` at module level. Logging is configured at
   application entry points via `setup_logging()` reading `config/logging.yaml` (`dictConfig` with
   `RichHandler(rich_tracebacks=True, log_time_format="[%X]")`).
5. **External Container Stream Capture**: Redirect external subprocess/container stderr streams using `LoggerWriter(logging.getLogger(f"external.mcp.{server_name}"))`.

```python
import logging

logger = logging.getLogger(__name__)

# Correct: Lazy formatting
logger.info("Processed %d items for source %s", item_count, source_id)
logger.error("Failed to connect to host %s: %s", host, error, exc_info=True)

# Incorrect: f-string formatting (DO NOT USE)
logger.info(f"Processed {item_count} items for source {source_id}")
```

## Quick Commands Reference

```bash
# Development
just setup          # Setup development environment
just run            # Run the assistant
just api            # Run API server
just test           # Run tests
just check          # Run all quality checks

# Code Quality
just format         # Format code with Black, Ruff, and isort
just lint           # Lint with Ruff, Mypy, Pydocstyle, Detect-secrets
just cc             # Run cyclomatic complexity checks (Radon)
just audit          # Audit dependencies (pip-audit)
just pre-commit     # Run all pre-commit hooks

# Git Operations
just git-init       # Initialize git repository
just commit "msg"   # Add and commit changes
just push           # Push to remote repository

# Environment
just direnv-allow   # Allow direnv to load environment
just env            # Show environment info
just packages       # Show installed packages

# AI Agent & RTK Optimization
rtk gain                      # Display token savings dashboard
rtk gain --history            # View token savings per command history
```

## When Making Changes

1. **Follow the established patterns** in the codebase
2. **Add type hints** to all new functions
3. **Write tests** for new functionality
4. **Update documentation** if needed
5. **Run quality checks** before committing (`just check` or `just pre-commit`)
6. **Consider security implications** of changes
7. **Think about performance** impact
8. **Maintain backward compatibility** when possible
9. **Update documentation** at `docs/` when needed

## Code Quality & Pre-commit Hooks

The project uses `pre-commit` to enforce strict code quality standards. The following tools are configured:

### 1. Hygiene & Formatting

- **Black**: Code formatting
- **Isort**: Import sorting
- **Ruff**: Fast linting (replaces flake8)
- **Yamllint**: YAML validation
- **Markdownlint-cli2**: Markdown style validation (MD013 line length limit: **120** characters)
- **Trailing whitespace & End-of-file**: Standard hygiene

### 2. Static Analysis & Type Checking

- **Mypy**: Static type checking (ignore-missing-imports enabled)

### 3. Security

- **Bandit**: Security analysis for Python
- **Semgrep**: Static analysis for security and bugs
- **Detect-secrets**: Secrets detection
- **Pip-audit**: Dependency vulnerability auditing

### 4. Code Quality & Maintenance

- **Pydocstyle**: Docstring validation (Google convention)
- **Codespell**: Spell checking
- **Xenon**: Cyclomatic complexity assertions
- **Jscpd**: Copy/paste detector (duplication check)

## Python Project Rules

### Code Style

- Follow PEP8 strictly.
- Max line length: **120** (for both Python code and Markdown documentation).
- Use `snake_case` for functions and variables.
- Use `PascalCase` for classes.

### Function Documentation

- Every public function must include a docstring in **Google style**.
- Private helpers may omit docstring if self-explanatory.

#### Function Documentation Example

"""
Short summary.

Args:
    param_name (type): Explanation.

Returns:
    type: Explanation.
"""

### Comments

- Use comments only to clarify *why*, not *what*.
- Avoid redundant comments.

### Structure

- Do not define more than one class per file.
- Functions longer than 30 lines should be refactored.

### Testing

- Every function added must include a unit test under `tests/`.

### Cyclomatic Complexity Rules (Xenon)

We use **Xenon** to strictly enforce cyclomatic complexity. The configuration is:

- **Max Absolute (Per Function)**: Grade D (Complexity <= 30)
- **Max Modules (Average per Module)**: Grade B (Complexity <= 10)
- **Max Average (Total Average)**: Grade B (Complexity <= 10)

If you exceed these limits, the build will fail.

**Development Guidelines:**

- **Target Complexity**: Keep functions simple (Complexity ≤ 5).
- **Refactoring Threshold**: Consider refactoring if complexity > 7.
- **Strict Limit**: Any function > 30 will be rejected by CI.

If you encounter high complexity:

- Extract helper functions.
- Use dictionaries for dispatch instead of `if/elif` chains.
- Use early returns to reduce nesting levels.

### Code Duplication (Jscpd)

We use **jscpd** to detect duplicated code.

- **Threshold**: Min 50 tokens, Min 5 lines.
- **Action**: Refactor duplicated code into shared helper functions or base classes.
