# python-lucide

[![CI](https://github.com/mmacpherson/python-lucide/actions/workflows/ci.yml/badge.svg)](https://github.com/mmacpherson/python-lucide/actions/workflows/ci.yml)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/mmacpherson/python-lucide/main.svg)](https://results.pre-commit.ci/latest/github/mmacpherson/python-lucide/main)

[![PyPI](https://img.shields.io/pypi/v/python-lucide.svg)](https://pypi.org/project/python-lucide/)
[![Python versions](https://img.shields.io/pypi/pyversions/python-lucide.svg)](https://pypi.org/project/python-lucide/)
[![Downloads](https://img.shields.io/pypi/dm/python-lucide.svg)](https://pypi.org/project/python-lucide/)

[![License](https://img.shields.io/github/license/mmacpherson/python-lucide.svg)](https://github.com/mmacpherson/python-lucide/blob/main/LICENSE)
[![Lucide Version](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmmacpherson%2Fpython-lucide%2Fmain%2F.github%2Flucide-version.json)](https://github.com/lucide-icons/lucide/releases)
[![Built with uv](https://img.shields.io/badge/Built%20with-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python package that provides easy access to all [Lucide
icons](https://lucide.dev/) as SVG strings. Just import and use any Lucide icon
in your Python projects, with no javascript in sight.

## Features
- 🎨 **Access 2,100+ Lucide icons** directly from Python
- 🔍 **Semantic search** - find icons by meaning, in the terminal or [in the browser](https://mmacpherson.github.io/python-lucide/)
- 🛠 **Customize icons** with classes, sizes, colors, and other SVG attributes
- 🚀 **Framework-friendly** with examples for FastHTML, Flask, Django, and more
- 📦 **Lightweight** with minimal dependencies
- 🔧 **Customizable icon sets** - include only the icons you need

## Installation
```bash
pip install python-lucide
```
This installs the package with a pre-built database of all Lucide icons, ready to use immediately.

Python 3.11–3.15 are supported, including semantic search (`python-lucide[search]`)
and full development/clustering tooling.

## Quick Start
```python
from lucide import lucide_icon

# Get an icon
svg = lucide_icon("house")

# Add CSS classes
svg = lucide_icon("settings", cls="icon icon-settings")

# Customize size
svg = lucide_icon("arrow-up", width="32", height="32")

# Customize colors (stroke for outline, fill for interior)
svg = lucide_icon("heart", stroke="red", fill="pink")

# Customize stroke properties
svg = lucide_icon("chart-line", stroke_width="3", stroke_linecap="round")
```

### Icon Customization
All Lucide icons use `stroke` for their outline color and `fill` for their interior color:
```python
# Looking for how to change colors? Use stroke and fill:
lucide_icon("user", stroke="blue")        # Blue outline
lucide_icon("user", fill="currentColor")  # Inherit color from CSS
lucide_icon("user", stroke="#ff6b6b")     # Hex colors work too
```

### Renamed icons and aliases

Every database build imports Lucide's alias mappings and deprecation metadata
from the selected upstream release. For example, `lucide_icon("album")` resolves
to `square-bookmark`, while keeping the requested name in its CSS classes.
Canonical names take precedence over aliases.

Prefer the current canonical name in new code:

```python
lucide_icon("square-bookmark")  # Preferred name
lucide_icon("album")            # Still works; deprecated upstream alias
```

Aliases marked deprecated by Lucide emit a standard Python `DeprecationWarning`
with the recommended replacement. Ordinary aliases do not warn. Warnings occur
on uncached renders and follow Python's warning filters; they are normally hidden
outside `__main__`. To see them during development, run your application with
`python -W default::DeprecationWarning app.py`. Existing databases without
deprecation metadata still resolve aliases without warnings.

### Database source and builds

The repository tracks `src/lucide/data/lucide-icons.sql`: a deterministic SQL
export with sorted tables and rows. The generated `.db` is ignored by Git.
The volatile `created_at` build timestamp is omitted from SQL; the upstream
version and all icon content, tags, categories, and alias metadata are retained.

`uv sync` reconstructs the local database as part of the editable build.
After changing branches or SQL, run `uv sync` again; SQL changes invalidate uv's
editable-build cache. `make restore-db` also restores a missing local database
without downloading icons. Source-only development via `PYTHONPATH=src` can
bootstrap it with `python build_support.py restore` before importing the package.

`make lucide-db TAG=1.45.0` downloads the selected upstream release, rebuilds
SQLite, and exports the updated SQL for review. Commit the SQL file alongside
the version and generated search-data changes. Use this target rather than
editing SQL or committing a generated database.

Packaging uses a Hatchling build hook: source distributions contain SQL and the
build helpers; wheels contain the reconstructed, validated SQLite database.
Wheel installation and runtime need no reconstruction, writes, downloads, or
additional dependencies. The separate search database remains a release asset.

## Semantic Search

Find icons by describing what you mean, not what they're called — in English
or [50+ languages](https://mmacpherson.github.io/python-lucide/):

<p align="center">
  <a href="https://mmacpherson.github.io/python-lucide/">
    <img src="https://raw.githubusercontent.com/mmacpherson/python-lucide/main/.github/images/search-english.png" width="49%" alt="Searching &quot;celebrate a big achievement&quot; returns trophy, award, medal, party-popper">
    <img src="https://raw.githubusercontent.com/mmacpherson/python-lucide/main/.github/images/search-multilingual.png" width="49%" alt="Searching in Japanese with the multilingual model returns key, user-key, lock icons">
  </a>
</p>

```bash
# One-off, no install (requires uv)
uvx --from "python-lucide[search]" lucide search "waiting for a download"

# Or install the search extra
pip install "python-lucide[search]"
lucide search "celebrate a big achievement"
```

<img src="https://raw.githubusercontent.com/mmacpherson/python-lucide/main/.github/images/search-cli.png" width="360" alt="Terminal output of lucide search: each result icon renders inline next to its name and match score">

In terminals supporting the Kitty graphics protocol (kitty, Ghostty,
WezTerm), the icons render inline as above — inside tmux too, with
`tmux set -g allow-passthrough on`. Elsewhere you get the plain text
list, as you do when output is piped. Setting `NO_COLOR` turns off colour.
(Rendering uses the cairo system library; if it's missing, the CLI prints a
hint.)

Icons are matched against AI-generated descriptions using the same embedding
model the [web app](https://mmacpherson.github.io/python-lucide/) uses,
so descriptive phrases ("an idea just occurred to me") work better than
keywords. Options:

- `--model multilingual` — search in 50+ languages (default `bge-small` ranks
  best for English)
- `--limit N` — number of results; `--verbose` — include each icon's description

The first search downloads the embedding model (~133 MB for `bge-small`,
~471 MB for `multilingual`) and the pre-built search index (~10 MB). Both are
cached, and later searches run locally. The index is stored in
`~/.cache/python-lucide/` and the models in `~/.cache/candle-embed/`.

To use a search database you built or downloaded yourself, set
`LUCIDE_SEARCH_DB_PATH` or pass `lucide search --search-db`. Without either,
`lucide search` uses a `lucide-search.db` sitting next to the icons database if
there is one. A path you name explicitly must exist and match this package's
search schema; otherwise you get an error, not a silent fallback to the cache or
a download.

The same search is available as a Python API:

```python
from lucide.search import search_icons

for r in search_icons("secure login", limit=5):
    print(r.name, r.score)
```

`search_icons` and the two helpers below also accept `db_path=`, which takes
precedence over `LUCIDE_SEARCH_DB_PATH`. The helpers inspect local search data
without ever downloading it:

```python
from lucide import get_icon_description, search_available

search_available()             # True once the search index is available locally
get_icon_description("house")  # Its AI-generated description, or None
```

Prefer not to install anything? The [browser version](https://mmacpherson.github.io/python-lucide/)
runs the whole pipeline client-side.

## Framework Integration Examples

### Starlette
```python
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route
from lucide import lucide_icon

def icon(request):
    icon_name = request.path_params["icon_name"]
    svg = lucide_icon(icon_name, cls="icon", stroke="currentColor")
    return Response(svg, media_type="image/svg+xml")

app = Starlette(routes=[Route("/icons/{icon_name}", icon)])
```

### FastAPI
```python
from fastapi import FastAPI
from fastapi.responses import Response
from lucide import lucide_icon

app = FastAPI()

@app.get("/icons/{icon_name}")
def get_icon(icon_name: str, size: int = 24, color: str = "currentColor"):
    svg = lucide_icon(icon_name, width=size, height=size, stroke=color)
    return Response(content=svg, media_type="image/svg+xml")
```

### FastHTML
```python
from fasthtml.common import *
from lucide import lucide_icon

app, rt = fast_app()

@rt('/')
def get():
    return Titled("Hello Icons",
        H1("Welcome"),
        # Wrap icon output in NotStr to prevent HTML escaping
        NotStr(lucide_icon("house", cls="icon")),
        P("This is a simple FastHTML app with Lucide icons.")
    )

serve()
```

### Flask
```python
from flask import Flask
from lucide import lucide_icon

app = Flask(__name__)

@app.route('/icons/<icon_name>')
def serve_icon(icon_name):
    svg = lucide_icon(icon_name, cls="icon", stroke="currentColor")
    return svg, 200, {'Content-Type': 'image/svg+xml'}
```

### Django
```python
# In your views.py
from django.http import HttpResponse
from lucide import lucide_icon

def icon_view(request, icon_name):
    svg = lucide_icon(icon_name, cls="icon-lg", width="32", height="32")
    return HttpResponse(svg, content_type='image/svg+xml')

# In your templates (as a template tag)
from django import template
from django.utils.safestring import mark_safe
from lucide import lucide_icon

register = template.Library()

@register.simple_tag
def icon(name, **kwargs):
    return mark_safe(lucide_icon(name, **kwargs))
```

## API Reference

### `lucide_icon()`
Retrieves and customizes a Lucide icon.
```python
lucide_icon(
    icon_name: str,
    cls: str = "",
    fallback_text: str | None = None,
    width: str | int | None = None,
    height: str | int | None = None,
    fill: str | None = None,
    stroke: str | None = None,
    stroke_width: str | int | None = None,
    stroke_linecap: str | None = None,
    stroke_linejoin: str | None = None,
) -> str
```
**Parameters:**
- `icon_name`: Name of the Lucide icon to retrieve
- `cls`: CSS classes to add to the SVG element (space-separated)
- `fallback_text`: Text to display if the icon is not found
- `width`: Width of the SVG element
- `height`: Height of the SVG element
- `fill`: Fill color for the icon
- `stroke`: Stroke color for the icon (outline color)
- `stroke_width`: Width of the stroke
- `stroke_linecap`: How the ends of strokes are rendered ("round", "butt", "square")
- `stroke_linejoin`: How corners are rendered ("round", "miter", "bevel")

**Returns:** SVG string. If the icon or database is unavailable, you get a
placeholder SVG instead. Successful renders are cached; placeholders are not, so
a repaired database or newly added icon is picked up without a restart.

**Example:**
```python
# Full customization example
icon = lucide_icon(
    "activity",
    cls="icon icon-activity animated",
    width=48,
    height=48,
    stroke="rgb(59, 130, 246)",
    stroke_width=2.5,
    stroke_linecap="round",
    stroke_linejoin="round"
)
```

### `get_icon_list()`
Returns a list of all available icon names.
```python
from lucide import get_icon_list

icons = get_icon_list()
print(f"Available icons: {len(icons)}")
print(icons[:5])  # ['activity', 'airplay', 'alarm-check', ...]
```

## Command Line

| Command | Purpose |
| --- | --- |
| `lucide search` | Find icons by meaning (needs the `search` extra) |
| `lucide db` | Build an icon database from a Lucide release |
| `lucide version` | Check for Lucide version updates |

Run `lucide <command> --help` for options. `lucide-db` is shorthand for
`lucide db`.

The search-data pipeline is not part of the installed package; in a checkout,
see [Search Data Maintenance](#search-data-maintenance) or run
`uv run python -m lucide_data --help`.

## Advanced Usage

### Building a Custom Icon Set
If you want to include only specific icons or use a different version of Lucide:
```bash
# Build with specific icons only
lucide-db -i house,settings,user,heart,star -o custom-icons.db

# Use a specific Lucide version
lucide-db -t 0.350.0 -o lucide-v0.350.0.db

# Build from a file listing icon names
echo -e "house\nsettings\nuser" > my-icons.txt
lucide-db -f my-icons.txt -o my-icons.db
```

### Using a Custom Database
Set the `LUCIDE_DB_PATH` environment variable:
```bash
export LUCIDE_DB_PATH=/path/to/custom-icons.db
python your-app.py
```
Or configure it in your Python code:
```python
import os
os.environ['LUCIDE_DB_PATH'] = '/path/to/custom-icons.db'

from lucide import lucide_icon
# Will now use your custom database
```

## Development
This project uses `uv` for fast dependency management and `pre-commit` for code quality.

### Setup
```bash
# Clone the repository
git clone https://github.com/mmacpherson/python-lucide.git
cd python-lucide

# Create a virtual environment and install dependencies
make env
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install pre-commit hooks
make install-hooks

# Run tests
make test

# Type check with ty (also run by pre-commit)
uv run ty check
```

### Rebuilding the Icon Database
```bash
# Rebuild with latest Lucide icons
make lucide-db

# Rebuild with specific version
make lucide-db TAG=0.350.0

# Check if version updates are available
make check-lucide-version
```

### Version Checking and Automation
The project includes automated version checking and update capabilities:

```bash
# Check for Lucide version updates and artifact status
make check-lucide-version

# Alternative: Use the CLI command directly
uv run check-lucide-version
```

**Weekly Automation**: The repository automatically checks for new Lucide releases every Sunday and creates update PRs when new versions are available.

### Search Data Maintenance
Descriptions and cluster theme names come from Gemini, so those steps only run
when you pass `ALLOW_PAID=1`:

```bash
make search-data              # Report what would be described, then build (free)
make search-data ALLOW_PAID=1 # Describe new and stale icons, then build
make data-check               # Strict, read-only check; the release gate
make recluster ALLOW_PAID=1   # Re-fit and rename every cluster
```

The weekly update places new icons into the existing cluster map. To re-fit the
map, run the **Re-cluster icons** workflow, which opens a PR listing the renamed
themes.

### Release Process
This project follows a manual release process (replace `X.Y.Z` with the new
version). The release stops if `make data-check` fails, so bring the search
data up to date on main first, and run **Re-cluster icons** if you want a fresh
map.

1. **Update version** in `pyproject.toml`:
   ```bash
   # Create release branch
   git checkout -b release/vX.Y.Z

   # Edit pyproject.toml to bump version
   # version = "X.Y.Z"

   # Commit and push
   git add pyproject.toml
   git commit -m "Bump version to X.Y.Z"
   git push -u origin release/vX.Y.Z
   ```

2. **Create and merge PR** for the version bump

3. **Tag the merged commit on main** with the same version:
   ```bash
   git checkout main && git pull
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

4. **Automatic publishing**: The `release.yml` workflow checks that the tag
   matches `pyproject.toml` and is on main, runs CI on the tagged commit,
   publishes that build to PyPI using trusted publishing, creates the GitHub
   Release, and attaches the search database built for that package version to
   the Lucide version's `search-v*` release.
   It then redeploys the web app, which shows the data of the latest release
   rather than whatever is on main.

## How It Works
The package comes with a pre-built SQLite database containing all Lucide icons. When you call `lucide_icon()`, it fetches the icon's SVG from the database and applies your customizations. This approach means:
- **Fast**: Icons are loaded from an efficient SQLite database
- **Offline**: No internet connection required at runtime
- **Customizable**: Build your own database with just the icons you need
- **Maintainable**: Update to newer Lucide versions by rebuilding the database

## License
This project is licensed under the MIT License - see the LICENSE file for details.
The Lucide icons themselves are also MIT licensed - see [Lucide's license](https://github.com/lucide-icons/lucide/blob/main/LICENSE).
