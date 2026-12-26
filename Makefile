.PHONY: setup setup-ml dev build test web-test py-test

setup:
	pnpm --dir web install
	uv sync --project python

setup-ml:
	uv sync --project python --extra ml

dev:
	pnpm --dir web dev --host 0.0.0.0

build:
	pnpm --dir web typecheck
	pnpm --dir web build

web-test:
	pnpm --dir web test

py-test:
	uv run --project python pytest

test: web-test py-test
