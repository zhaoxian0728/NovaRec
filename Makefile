.PHONY: install test lint api
install:
	pip install -r requirements.txt && pip install -e .
test:
	pytest
lint:
	ruff check src tests scripts
api:
	uvicorn novarec.serve.api:app --reload --port 8000
