.PHONY: install dev test lint selftest demo ui clean

install:            ## Install runtime dependencies
	pip install -r requirements.txt

dev:                ## Install runtime + development dependencies
	pip install -r requirements-dev.txt

test:               ## Run the test-suite (offline, no API key needed)
	pytest

lint:               ## Static checks
	ruff check src app tests

selftest:           ## Exercise the whole graph offline
	python -m rpa selftest

demo:               ## Generate a brief from the bundled sample paper (offline)
	python -m rpa analyze samples/sample_paper.txt --provider mock --out output

ui:                 ## Launch the web interface
	streamlit run app/streamlit_app.py

clean:
	rm -rf output logs .pytest_cache .ruff_cache **/__pycache__
