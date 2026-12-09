.PHONY: test lint typecheck doctor verify-all check

UV ?= uv run
PYTHON ?= python

test:
	$(UV) pytest -v --cov=llama_mcp_bridge --cov-branch --cov-report=json --cov-report=term-missing
	$(UV) $(PYTHON) scripts/check_per_file_coverage.py --min-file 85 --min-total 90 --group 95:src/llama_mcp_bridge/enterprise --group 100:src/llama_mcp_bridge/enterprise/audit.py,src/llama_mcp_bridge/enterprise/policy.py

lint:
	$(UV) ruff check .

typecheck:
	$(UV) mypy src

doctor:
	$(UV) llama-mcp-install --doctor

verify-all:
	$(UV) llama-mcp-install --verify-all

check: lint typecheck test
