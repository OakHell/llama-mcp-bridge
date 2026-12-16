.PHONY: test test-memory lint typecheck doctor verify-all check

UV ?= uv run
PYTHON ?= python

test:
	$(UV) pytest -v -m "not memory" --cov=llama_mcp_bridge --cov-branch --cov-report=json --cov-report=term-missing
	$(UV) pare-py check --fail-on-warn

test-memory:
	$(UV) pytest -v --no-cov -m memory tests/memory

lint:
	$(UV) ruff check .

typecheck:
	$(UV) mypy src

doctor:
	$(UV) llama-mcp-install --doctor

verify-all:
	$(UV) llama-mcp-install --verify-all

check: lint typecheck test
