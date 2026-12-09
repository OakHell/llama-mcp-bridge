.PHONY: test lint typecheck doctor verify-all check

UV ?= uv run
PYTHON ?= python

test:
	$(UV) pytest -v --cov=llama_mcp_bridge --cov-branch --cov-report=json --cov-report=term-missing
	$(UV) $(PYTHON) scripts/check_per_file_coverage.py --min-file 75 --min-total 80 --group 85:supervisor.py,custom_tools.py,inspector.py,discovery.py,models_cli.py,gguf_header.py,ollama_import.py,lmstudio_import.py,hardware.py,presets.py,diagnostics.py,installer.py,service_install.py,skill_install.py,config_cli.py,signing.py,bridge.py,chat_lite.py

lint:
	$(UV) ruff check .

typecheck:
	$(UV) mypy src

doctor:
	$(UV) llama-mcp-install --doctor

verify-all:
	$(UV) llama-mcp-install --verify-all

check: lint typecheck test
