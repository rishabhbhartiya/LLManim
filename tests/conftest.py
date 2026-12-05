import pytest


@pytest.fixture(autouse=True)
def _isolated_manim_media(tmp_path, monkeypatch):
    """Keep Manim's cache/output (SVGs, text, tex) out of the repo during tests."""
    from manim import config

    old = config.media_dir
    config.media_dir = str(tmp_path / "media")
    yield
    config.media_dir = old


@pytest.fixture
def latex_off():
    """Run a test in no-LaTeX mode and restore the previous mode afterwards."""
    import llmanim

    previous = llmanim.get_latex_mode()
    llmanim.set_latex_mode("off")
    yield
    llmanim.set_latex_mode(previous)
