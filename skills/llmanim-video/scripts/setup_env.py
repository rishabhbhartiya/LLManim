#!/usr/bin/env python3
"""
Make sure LLManim (>= 0.1.4) and everything it needs is usable. Safe to re-run; does nothing if all is well.

    python scripts/setup_env.py

Order of preference for the llmanim package itself:
  1. already installed at a new-enough version
  2. PyPI (picks up newer releases automatically)
  3. a wheel in assets/wheels/, if one is present (optional offline fallback)

Set PYTHON=/path/to/python to target a different interpreter (used by the tests).
"""
import glob
import os
import shutil
import subprocess
import sys

MIN = (0, 1, 4)
PY = os.environ.get("PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
WHEELS = sorted(glob.glob(os.path.join(HERE, "..", "assets", "wheels", "llmanim-*.whl")))
APT = ["ffmpeg", "pkg-config", "libcairo2-dev", "libpango1.0-dev", "python3-dev", "build-essential"]


def run(cmd, quiet=True):
    return subprocess.run(cmd, capture_output=quiet, text=True)


def py(code):
    return run([PY, "-c", code])


def installed_version():
    r = py("import llmanim; print(llmanim.__version__)")
    if r.returncode != 0:
        return None
    try:
        return tuple(int(x) for x in r.stdout.strip().split("+")[0].split(".")[:3])
    except ValueError:
        return None


def manim_importable():
    return py("import manim, manimpango").returncode == 0


def in_venv():
    return py("import sys; print(sys.prefix != sys.base_prefix)").stdout.strip() == "True"


def have_pango_headers():
    return shutil.which("pkg-config") is not None and run(["pkg-config", "--exists", "pangocairo"]).returncode == 0


def apt_install():
    """System libraries Manim needs (Cairo, Pango, ffmpeg). Needs root or sudo."""
    if not shutil.which("apt-get"):
        print("  ! apt-get not found - install ffmpeg, Cairo and Pango with your package manager "
              "(macOS: brew install cairo pango pkg-config ffmpeg).")
        return False
    sudo = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else None)
    if sudo is None:
        print("  ! not root and no sudo: cannot install system packages.")
        return False
    print("  installing system libraries (ffmpeg, Cairo, Pango) ...")
    run(sudo + ["apt-get", "update", "-qq"])
    r = run(sudo + ["apt-get", "install", "-y", "-qq"] + APT)
    if r.returncode != 0:
        print("  ! apt-get failed:", (r.stderr or "")[-400:])
        return False
    return True


def pip_install(*args):
    cmd = [PY, "-m", "pip", "install", "--quiet", *args]
    if not in_venv():
        cmd.append("--break-system-packages")
    return run(cmd)


def main():
    print(f"python: {PY}")

    # 1. System libraries first: building Manim's own dependencies from source fails without them.
    if not shutil.which("ffmpeg") or (not manim_importable() and not have_pango_headers()):
        apt_install()

    # 2. The llmanim package.
    v = installed_version()
    if v is None or v < MIN:
        want = ".".join(map(str, MIN))
        print(f"  llmanim {'not installed' if v is None else 'is ' + '.'.join(map(str, v))}; need >= {want}")
        r = pip_install(f"llmanim>={want}")
        v = installed_version()
        if (r.returncode != 0 or v is None or v < MIN) and WHEELS:
            print(f"  PyPI has no llmanim >= {want} yet; using the bundled wheel {os.path.basename(WHEELS[-1])}")
            r = pip_install(WHEELS[-1])
            if r.returncode != 0:
                print((r.stderr or "")[-1500:])
            v = installed_version()
    if v is None or v < MIN:
        print("FAILED: could not install llmanim >= 0.1.4.\n"
              "  Try: pip install --break-system-packages \"llmanim>=0.1.4\"   and read the error it prints.")
        return 1
    print(f"  llmanim {'.'.join(map(str, v))} OK")

    # 3. Verify the whole toolchain (ffmpeg, Pango, Manim; LaTeX is optional).
    r = run([PY, "-m", "llmanim", "doctor"])
    print(r.stdout.rstrip())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
