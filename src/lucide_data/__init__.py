"""Maintainer-only search-data pipeline for python-lucide.

Describes icons with a VLM, embeds them, lays them out on the cluster map
and builds the search database that ``lucide.search`` downloads. Not part of
the published wheel: it needs the dev dependency group and the committed
data files. Run it with ``python -m lucide_data`` (or the Makefile targets).
"""
