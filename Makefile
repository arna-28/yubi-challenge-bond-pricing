IMAGE ?= yubi-bond-pricer:latest

.PHONY: run build test demo bench local-install clean

## One command: build the container, run tests + end-to-end demo + benchmark
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Local (no Docker) equivalents
local-install:
	python -m pip install --no-deps -r requirements.lock && python -m pip install --no-deps -e .

test:
	python -m pytest -q

demo:
	python -m bondpricer demo

bench:
	python -m bondpricer bench --quotes 100000

clean:
	rm -rf out .pytest_cache .hypothesis build *.egg-info src/*.egg-info
