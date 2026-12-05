.PHONY: run test benchmark tournament docker-build docker-run clean

PYTHON ?= python
PYTHONPATH := src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m amm.cli run --steps 3000 --seeds 5 --output-dir reports

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m amm.cli benchmark --steps 5000 --seeds 5

tournament:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m amm.cli tournament --steps 5000 --rounds 5

docker-build:
	docker build -t sentinel-amm:latest .

docker-run:
	docker run --rm -v "$(PWD)/reports:/app/reports" sentinel-amm:latest

clean:
	rm -rf reports __pycache__ .pytest_cache src/amm/__pycache__ tests/__pycache__
