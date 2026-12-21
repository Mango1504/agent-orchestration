PY := .venv/bin/python
.PHONY: setup demo run test eval
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
demo:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8002
run: demo
test:
	$(PY) -m pytest tests -q
eval:
	$(PY) eval/run_eval.py
