.PHONY: test lint typecheck doctor verify-all check

test:
	uv run pytest -v --cov=llama_mcp_bridge --cov-branch --cov-report=json --cov-report=term-missing
	uv run python scripts/check_per_file_coverage.py --min-file 75 --min-total 80 --group 85:supervisor.py,custom_tools.py,inspector.py,discovery.py

lint:
	uv run ruff check .

typecheck:
	uv run mypy src

doctor:
	uv run llama-mcp-install --doctor

verify-all:
	uv run llama-mcp-install --verify-all

check: lint typecheck test
