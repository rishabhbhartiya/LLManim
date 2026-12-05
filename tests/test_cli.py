"""Tests for the `llmanim` command-line interface."""
import shutil
import sys

import pytest

from llmanim import cli


def test_all_demo_files_ship_in_the_package():
    for d in cli.DEMOS:
        assert (cli.examples_dir() / d.filename).is_file(), d.filename


@pytest.mark.parametrize("name", ["token", "1", "TOKEN", "attention", "mha", "01_what_is_a_token"])
def test_find_demo_resolves_names_and_aliases(name):
    assert cli.find_demo(name) is not None


def test_find_demo_unknown():
    assert cli.find_demo("nope") is None


def test_list_exits_zero(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "attention" in out and "forward" in out


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_demo_unknown_name_fails():
    assert cli.main(["demo", "does-not-exist"]) == 2


def test_demo_dry_run_builds_a_manim_command(capsys, tmp_path):
    rc = cli.main(["demo", "attention", "-q", "m", "--dry-run", "-o", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "manim" in out and "-qm" in out and "AttentionMechanism" in out
    assert "03_attention_mechanism.py" in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert "llmanim" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_doctor_passes_on_a_working_install(capsys):
    assert cli.main(["doctor"]) == 0
    assert "manim" in capsys.readouterr().out


def test_python_dash_m_entrypoint():
    import subprocess

    r = subprocess.run([sys.executable, "-m", "llmanim", "list"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "attention" in r.stdout


# ───────────────────────── spec commands ─────────────────────────
def test_validate_ok_and_failure(tmp_path, capsys):
    good = tmp_path / "g.yaml"
    good.write_text("scenes:\n  - {type: title, text: Hi}\n")
    assert cli.main(["validate", str(good)]) == 0
    assert "OK: 1 scene" in capsys.readouterr().out
    bad = tmp_path / "b.yaml"
    bad.write_text("scenes:\n  - {type: atention}\n  - {type: tokens}\n")
    assert cli.main(["validate", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "2 problem" in err and "attention" in err


def test_schema_command_outputs_json_and_markdown(capsys):
    import json

    assert cli.main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "LLManim video spec"
    assert cli.main(["schema", "--markdown"]) == 0
    assert "### `attention`" in capsys.readouterr().out


def test_blocks_command(capsys):
    assert cli.main(["blocks"]) == 0 and "hypothesis_test" in capsys.readouterr().out
    assert cli.main(["blocks", "clt"]) == 0 and "Example" in capsys.readouterr().out
    assert cli.main(["blocks", "histgram"]) == 2
    assert "histogram" in capsys.readouterr().err


def test_init_writes_a_valid_starter(tmp_path, capsys):
    dest = tmp_path / "s.yaml"
    assert cli.main(["init", "stats", "-o", str(dest)]) == 0
    assert cli.main(["validate", str(dest)]) == 0
    assert cli.main(["init", "stats", "-o", str(dest)]) == 1          # refuses to overwrite
    assert cli.main(["init", "stats", "-o", str(dest), "--force"]) == 0


def test_closed_pipe_does_not_dump_a_traceback():
    import subprocess

    p = subprocess.Popen([sys.executable, "-m", "llmanim", "blocks"], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    p.stdout.readline()
    p.stdout.close()                       # like `| head -1`
    err = p.stderr.read()
    p.wait(timeout=60)
    assert "Traceback" not in err and "BrokenPipeError" not in err
