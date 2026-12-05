# All metadata lives in pyproject.toml (PEP 621). This shim only exists so that
# very old tooling that still looks for a setup.py keeps working.
from setuptools import setup

setup()
