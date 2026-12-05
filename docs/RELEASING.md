# Releasing LLManim

## 1. Version

The version lives in one place: `version` in `pyproject.toml`. `llmanim.__version__`, `llmanim --version` and the docs
read it from the installed package. Add the changes to `CHANGELOG.md` under the new version.

## 2. Check locally

```bash
source .venv/bin/activate
pip install -e ".[dev]" build twine
python -c "import llmanim; print(llmanim.__version__)"   # must print the new version
pytest -q -m "not slow"
pytest -q -m slow            # renders real videos, about 4 minutes
rm -rf dist build *.egg-info
python -m build
twine check dist/*           # both files PASSED
```

## 3. Publish

```bash
git checkout main && git pull
git add -A && git commit -m "Release X.Y.Z" && git push origin main
git tag vX.Y.Z && git push origin vX.Y.Z
```

Then create the GitHub Release for the tag (web: Releases, Draft a new release, choose the tag). Publishing the
release runs `.github/workflows/publish.yml` (PyPI Trusted Publishing). Without Trusted Publishing, upload by hand:

```bash
twine upload dist/*          # username __token__, password: a pypi-... token
```

PyPI never accepts the same version twice. If something is wrong, fix it and release the next version.

Verify:

```bash
python -m venv /tmp/v && /tmp/v/bin/pip install -U llmanim
/tmp/v/bin/llmanim --version
/tmp/v/bin/llmanim doctor
```

## 4. Claude skill

The skill is the folder `skills/llmanim-video/`. Build the file that claude.ai uploads from it:

```bash
cd skills
find llmanim-video -name __pycache__ -type d -prune -exec rm -rf {} +
zip -r ../llmanim-video.skill llmanim-video
cd ..
```

Attach `llmanim-video.skill` to the GitHub Release (drag it into "Attach binaries" when creating the release, or
edit the release afterwards). Before building, check that `MIN` in `skills/llmanim-video/scripts/setup_env.py` and the
version mentions in `skills/llmanim-video/SKILL.md` are not newer than what is on PyPI, and that
`references/scenes.md` still matches `llmanim schema --markdown`.

## 5. Docs

Read the Docs rebuilds on every push to `main`. After tagging, activate the new version in the RTD dashboard.
Local build:

```bash
pip install -r docs/requirements.txt && pip install -e .
sphinx-build -b html docs/source docs/_build/html
```
