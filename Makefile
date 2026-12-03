# Makefile for python-lucide development

# Variables
UV_CMD := uv
PRE_COMMIT_CMD := $(UV_CMD) run pre-commit
PYTEST_CMD := $(UV_CMD) run pytest
LUCIDE_CMD := $(UV_CMD) run lucide
# Maintainer-only search-data pipeline (dev-only package, not in the wheel)
LUCIDE_DATA_CMD := $(UV_CMD) run python -m lucide_data

# Get default Lucide tag from the package's config.py
PYTHON_CMD_FOR_TAG := $(UV_CMD) run python -c "from lucide.config import DEFAULT_LUCIDE_TAG; print(DEFAULT_LUCIDE_TAG)"
DEFAULT_LUCIDE_TAG := $(shell $(PYTHON_CMD_FOR_TAG))
# Allow overriding the tag via make argument, e.g., make lucide-db TAG=0.500.0
TAG ?= $(DEFAULT_LUCIDE_TAG)
DB_OUTPUT_PATH := src/lucide/data/lucide-icons.db
SEARCH_DB_OUTPUT_PATH := src/lucide/data/lucide-search.db
DESCRIPTIONS_JSONL := src/lucide/data/gemini-icon-descriptions.jsonl
VENV_DIR := .venv

# Phony targets prevent conflicts with files of the same name.
.PHONY: help default env lucide-db restore-db describe build-search recluster data-check search-data lucide-db-full test install-hooks update-hooks run-hooks-all-files check-lucide-version clean nuke

# Default target
default: help

help:
	@echo "Makefile for python-lucide development"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Available targets:"
	@echo "  help                   Show this help message."
	@echo "  env                    Set up the development environment (creates $(VENV_DIR) and installs dependencies)."
	@echo "  lucide-db              (Re)builds the Lucide icon database into $(DB_OUTPUT_PATH)."
	@echo "                         Uses TAG=$(TAG). Default TAG is read from src/lucide/config.py (currently $(DEFAULT_LUCIDE_TAG))."
	@echo "                         Example: make lucide-db TAG=0.520.0"
	@echo "  restore-db             Restore SQLite from the checked-in SQL without downloading icons."
	@echo "  describe               Describe new/stale icons via VLM (paid: needs ALLOW_PAID=1 and GEMINI_API_KEY; dry run otherwise)."
	@echo "  build-search           Embed descriptions, place new icons on the map, build the search DB (free)."
	@echo "  recluster              Re-fit the cluster layout and rename clusters (paid: ALLOW_PAID=1)."
	@echo "  data-check             Report missing/stale/legacy descriptions and layout coverage (read-only)."
	@echo "  search-data            Run describe + build-search."
	@echo "  lucide-db-full         Build icons database + search data."
	@echo "  test                   Run tests using pytest."
	@echo "  install-hooks          Install pre-commit hooks."
	@echo "  update-hooks           Update pre-commit hooks to latest version."
	@echo "  run-hooks-all-files    Run all pre-commit hooks on all files."
	@echo "  check-lucide-version   Check if Lucide version/artifacts need updating."
	@echo "  clean                  Remove build artifacts, __pycache__, .pytest_cache, .ruff_cache, coverage data, etc."
	@echo "  nuke                   A more thorough clean: runs 'clean', 'uv cache clean', and removes $(VENV_DIR)."
	@echo ""

env:
	@echo "Installing/updating development dependencies into $(VENV_DIR)..."
	$(UV_CMD) sync --dev
	@echo "Development environment ready in $(VENV_DIR)/."

lucide-db:
	@echo "Building Lucide icon database with tag $(TAG) into $(DB_OUTPUT_PATH)..."
	@mkdir -p src/lucide/data # Ensure data directory exists
	$(LUCIDE_CMD) db -o $(DB_OUTPUT_PATH) -t $(TAG) -v
	$(UV_CMD) run --no-sync python build_support.py export
	@echo "Database build complete: $(DB_OUTPUT_PATH)"

restore-db:
	$(UV_CMD) run python build_support.py restore

# Paid steps (describe, recluster) only run with ALLOW_PAID=1; without it,
# describe reports what it would do and recluster refuses. Any other value is
# an error, so ALLOW_PAID=0 or ALLOW_PAID=false can't turn paid calls on.
ALLOW_PAID ?=
ifeq ($(ALLOW_PAID),1)
PAID_FLAG := --allow-paid
else ifeq ($(ALLOW_PAID),)
PAID_FLAG :=
else
$(error ALLOW_PAID must be 1 or unset, not "$(ALLOW_PAID)")
endif

describe:
	@echo "Generating icon descriptions..."
	$(LUCIDE_DATA_CMD) describe --icons-db $(DB_OUTPUT_PATH) --descriptions-file $(DESCRIPTIONS_JSONL) $(PAID_FLAG) -v

CLUSTERS_JSON := src/lucide/data/lucide-icon-clusters.json

DATA_PATHS := --icons-db $(DB_OUTPUT_PATH) --descriptions-file $(DESCRIPTIONS_JSONL) --clusters-file $(CLUSTERS_JSON)

# Embeds once, places icons new since the last fit into the existing map
# (free), and writes the search DB.
build-search:
	@echo "Building search DB from descriptions..."
	$(LUCIDE_DATA_CMD) build-search $(DATA_PATHS) -o $(SEARCH_DB_OUTPUT_PATH) -v

# Full re-fit and rename of every cluster (paid naming). A deliberate step,
# not part of the weekly update.
# Extra flags, e.g. RECLUSTER_FLAGS="--summary-json summary.json"
RECLUSTER_FLAGS ?=
recluster:
	@echo "Re-fitting and renaming semantic clusters..."
	$(LUCIDE_DATA_CMD) cluster $(DATA_PATHS) -o $(SEARCH_DB_OUTPUT_PATH) $(PAID_FLAG) $(RECLUSTER_FLAGS) -v

# Strict by default (the release gate); CHECK_FLAGS=--report-only to only report
CHECK_FLAGS ?=
data-check:
	$(LUCIDE_DATA_CMD) data check $(DATA_PATHS) --search-db $(SEARCH_DB_OUTPUT_PATH) $(CHECK_FLAGS)

search-data: describe build-search

lucide-db-full: lucide-db search-data

test:
	@echo "Running tests..."
	$(PYTEST_CMD)

install-hooks:
	@echo "Installing pre-commit hooks..."
	$(PRE_COMMIT_CMD) install

update-hooks:
	@echo "Updating pre-commit hooks..."
	$(PRE_COMMIT_CMD) autoupdate

run-hooks-all-files:
	@echo "Running all pre-commit hooks on all files..."
	$(PRE_COMMIT_CMD) run --all-files

check-lucide-version:
	@echo "Checking Lucide version and artifact status..."
	$(UV_CMD) run check-lucide-version

clean:
	@echo "Cleaning up project..."
	find . -type f -name '*.py[co]' -delete
	find . -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf build/ dist/ .eggs/ *.egg-info/ site/
	rm -rf .pytest_cache/ .ruff_cache/ htmlcov/ .coverage .coverage.* coverage.xml
	rm -f lucide-icons.db # Remove db if built in root by mistake
	@echo "Clean complete."

nuke: clean
	@echo "Nuking project (includes 'clean', 'uv cache clean', and removing $(VENV_DIR))..."
	$(UV_CMD) cache clean
	rm -rf $(VENV_DIR)/
	@echo "Nuke complete."
