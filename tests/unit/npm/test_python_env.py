"""The npm installer's choice of Python, run through node with stand-in uv/pip/python commands."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NODE = shutil.which("node")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(NODE is None, reason="needs node"),
    pytest.mark.skipif(sys.platform == "win32", reason="the stand-in commands are shell scripts"),
]

BLOCKED_PIP = '[ "$1" = --version ] || { echo "error: externally-managed-environment" >&2; exit 1; }'
# Stand-in for the Python inside an environment: records pip calls, answers --version.
ENV_PYTHON = r"""#!/bin/sh
echo "env-python $*" >> "$CALLS"
case "$*" in *"symfluence --version"*) echo "SYMFLUENCE $FAKE_VERSION";; esac
"""


@pytest.fixture
def npm(tmp_path):
    """A copy of the npm package and an otherwise empty PATH to put commands on."""
    package = tmp_path / "npm package"  # the space is deliberate
    shutil.copytree(REPO / "npm", package, ignore=shutil.ignore_patterns("dist", "python-env", "node_modules"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("sh", "cat", "mkdir", "chmod", "cp", "ls", "grep", "which"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    (tmp_path / "env_python").write_text(ENV_PYTHON)
    (tmp_path / "env_python").chmod(0o755)
    return Npm(package, bin_dir, tmp_path)


class Npm:
    def __init__(self, package, bin_dir, tmp_path):
        self.package, self.bin_dir, self.tmp_path = package, bin_dir, tmp_path
        self.calls_file = tmp_path / "calls"
        self.private_python = package / "python-env" / "bin" / "python"
        self.version = json.loads((package / "package.json").read_text())["version"]
        self.env = {
            "PATH": str(bin_dir), "HOME": str(tmp_path), "CALLS": str(self.calls_file),
            "FAKE_VERSION": self.version, "ENV_PYTHON": str(tmp_path / "env_python"),
        }

    def command(self, name, body):
        path = self.bin_dir / name
        path.write_text(f'#!/bin/sh\necho "{name} $*" >> "$CALLS"\n{body}\n')
        path.chmod(0o755)

    def python(self, name, version):
        """A Python that reports `version` and can create environments."""
        self.command(name, f"""case "$*" in
  *sys.version_info*) echo {version};;
  *"-m venv"*) mkdir -p "$3/bin"; cp "$ENV_PYTHON" "$3/bin/python";;
  *) exit 1;;
esac""")

    def uv(self, *, venv_active):
        self.command("uv", f"""case "$*" in
  --version) echo "uv 1";;
  venv*) for d; do :; done; mkdir -p "$d/bin"; cp "$ENV_PYTHON" "$d/bin/python";;
  "pip install --python"*) ;;
  *) {'exit 0' if venv_active else 'echo "error: No virtual environment found" >&2; exit 2'};;
esac""")

    def make_private_env(self):
        self.private_python.parent.mkdir(parents=True)
        shutil.copy(self.tmp_path / "env_python", self.private_python)

    def install(self, **env):
        return self._node("-e", "require('./install.js').tryInstallPython()", **env)

    def symfluence(self, *args, **env):
        return self._node("bin/symfluence", *args, **env)

    def _node(self, *args, **env):
        return subprocess.run([NODE, *args], cwd=self.package, env={**self.env, **env},
                              capture_output=True, text=True, timeout=60)

    @property
    def calls(self):
        return self.calls_file.read_text().splitlines() if self.calls_file.exists() else []


def test_active_python_is_used_when_it_accepts_the_package(npm):
    npm.uv(venv_active=True)
    result = npm.install()
    assert result.returncode == 0, result.stderr
    assert f"uv pip install --upgrade symfluence=={npm.version}" in npm.calls
    assert not npm.private_python.exists()


def test_successful_normal_install_removes_an_old_private_environment(npm):
    npm.make_private_env()
    npm.uv(venv_active=True)
    assert npm.install().returncode == 0
    assert not npm.private_python.exists()


def test_blocked_python_falls_back_to_a_private_environment_with_uv(npm):
    npm.uv(venv_active=False)
    npm.command("pip3", BLOCKED_PIP)
    result = npm.install()
    assert result.returncode == 0, result.stderr
    assert npm.private_python.exists()
    assert f"uv pip install --python {npm.private_python} symfluence=={npm.version}" in npm.calls
    assert f"pip3 install --upgrade symfluence=={npm.version}" in npm.calls
    # A blocked Python is expected here, so its long error is not shown.
    assert "externally-managed-environment" not in result.stdout + result.stderr


def test_without_uv_a_supported_python_makes_the_environment(npm):
    npm.command("pip3", BLOCKED_PIP)
    npm.python("python3", "3.15")
    npm.python("python3.11", "3.11")
    result = npm.install()
    assert result.returncode == 0, result.stderr
    assert f"pip3 install --upgrade symfluence=={npm.version}" in npm.calls
    assert any(c.startswith("python3.11 -m venv") for c in npm.calls)
    assert not any(c.startswith("python3 -m venv") for c in npm.calls)
    assert f"env-python -m pip install symfluence=={npm.version}" in npm.calls


@pytest.mark.parametrize("optional, code", [("", 1), ("1", 0)])
def test_no_usable_python_fails_unless_python_is_optional(npm, optional, code):
    npm.command("pip3", BLOCKED_PIP)
    npm.python("python3", "3.15")
    result = npm.install(SYMFLUENCE_OPTIONAL_PYTHON=optional)
    assert result.returncode == code
    assert "Install uv, or Python >=3.11,<3.14" in result.stderr
    assert not npm.private_python.exists()


def test_failed_private_install_leaves_no_environment_behind(npm):
    npm.command("pip3", BLOCKED_PIP)
    npm.python("python3.12", "3.12")
    (npm.tmp_path / "env_python").write_text("#!/bin/sh\nexit 1\n")
    assert npm.install().returncode == 1
    assert not npm.private_python.exists()


def test_other_errors_from_pip_are_shown(npm):
    npm.command("pip3", '[ "$1" = --version ] || { echo "no space left" >&2; exit 1; }')
    assert "no space left" in npm.install().stderr


def test_command_runs_in_the_private_environment_before_the_system_python(npm):
    npm.make_private_env()
    npm.command("python3", 'echo "SYMFLUENCE 0.0.1"')
    result = npm.symfluence("workflow", "list")
    assert result.returncode == 0, result.stderr
    assert npm.calls[-1] == "env-python -m symfluence workflow list"
    assert "Warning" not in result.stderr


@pytest.mark.parametrize("variable", ["VIRTUAL_ENV", "CONDA_PREFIX"])
def test_activated_environment_with_symfluence_wins(npm, variable):
    npm.make_private_env()
    npm.command("python3", 'echo "SYMFLUENCE $FAKE_VERSION"')
    npm.symfluence("workflow", "list", **{variable: "/some/env"})
    assert npm.calls[-1] == "python3 -m symfluence workflow list"


def test_activated_environment_without_symfluence_uses_the_private_one(npm):
    npm.make_private_env()
    npm.command("python3", "exit 1")
    npm.symfluence("workflow", "list", VIRTUAL_ENV="/some/env")
    assert npm.calls[-1] == "env-python -m symfluence workflow list"


def test_version_warning_names_the_private_python(npm):
    npm.make_private_env()
    result = npm.symfluence("workflow", "list", FAKE_VERSION="0.0.1")
    assert f'"{npm.private_python}" -m pip install --upgrade' in result.stderr


@pytest.mark.parametrize("installed", [True, False])
def test_openblas_from_homebrew_is_recognised(npm, installed):
    npm.command("brew", "exit 0" if installed else "exit 1")
    script = ("const i = require('./install.js');"
              "console.log(i.checkDep(i.RUNTIME_DEPS.find((d) => d.name === 'OpenBLAS')))")
    # CONDA_PREFIX set so the check cannot see this machine's own /lib.
    out = npm._node("-e", script, CONDA_PREFIX=str(npm.tmp_path / "none")).stdout
    assert "brew list --versions openblas" in npm.calls
    assert out.strip() == str(installed).lower()


def test_python_versions_match_pyproject():
    source = (REPO / "npm" / "lib" / "python-env.js").read_text()
    wanted = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["requires-python"]
    assert f"PYTHON_RANGE = '{wanted}'" in source
    low, high = (int(n) for n in re.fullmatch(r">=3\.(\d+),<3\.(\d+)", wanted).groups())
    listed = re.search(r"PYTHON_VERSIONS = \[(.*)\]", source).group(1)
    assert set(re.findall(r"3\.(\d+)", listed)) == {str(n) for n in range(low, high)}
