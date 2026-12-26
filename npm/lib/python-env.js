/**
 * Private Python environment for the npm package.
 *
 * Homebrew and recent Linux distributions refuse `pip install` into their own
 * Python (PEP 668), and the default Python can be a version SYMFLUENCE does
 * not support. In those cases install.js puts the Python package in an
 * environment inside this npm package, and bin/symfluence runs it from there.
 * npm deletes the environment together with the package on upgrade/uninstall.
 */

const { execFileSync, execSync } = require('child_process');
const path = require('path');
const fs = require('fs');

const PRIVATE_ENV_DIR = path.join(__dirname, '..', 'python-env');

// Keep in step with requires-python in pyproject.toml.
const PYTHON_RANGE = '>=3.11,<3.14';
const PYTHON_VERSIONS = ['3.12', '3.13', '3.11'];

function envPython(envDir) {
  return process.platform === 'win32'
    ? path.join(envDir, 'Scripts', 'python.exe')
    : path.join(envDir, 'bin', 'python');
}

/**
 * @param {string} [envDir]
 * @returns {string|null} The private environment's Python, or null if there is none
 */
function privatePython(envDir = PRIVATE_ENV_DIR) {
  const python = envPython(envDir);
  return fs.existsSync(python) ? python : null;
}

function removePrivateEnv(envDir = PRIVATE_ENV_DIR) {
  fs.rmSync(envDir, { recursive: true, force: true });
}

/**
 * Interpreters to look for `symfluence` in, best first.
 *
 * An environment the user has activated wins over the private one; otherwise
 * the private one wins, so an old install in the system Python cannot shadow it.
 * @returns {string[]}
 */
function pythonCandidates(env = process.env, envDir = PRIVATE_ENV_DIR) {
  const ambient = ['python3', 'python'];
  const own = privatePython(envDir);
  if (!own) return ambient;
  return env.VIRTUAL_ENV || env.CONDA_PREFIX ? [...ambient, own] : [own, ...ambient];
}

/**
 * Find a Python version that SYMFLUENCE supports.
 * @returns {{ exe: string, args: string[] } | null}
 */
function findSupportedPython() {
  const candidates = PYTHON_VERSIONS.map((v) => (process.platform === 'win32'
    ? { exe: 'py', args: [`-${v}`] }
    : { exe: `python${v}`, args: [] }));
  candidates.push({ exe: 'python3', args: [] }, { exe: 'python', args: [] });

  for (const { exe, args } of candidates) {
    try {
      const version = execFileSync(
        exe, [...args, '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'],
        { encoding: 'utf8', timeout: 10000, stdio: ['ignore', 'pipe', 'ignore'] }
      ).trim();
      if (PYTHON_VERSIONS.includes(version)) return { exe, args };
    } catch { /* not available */ }
  }
  return null;
}

function hasUv() {
  try {
    execSync('uv --version', { stdio: 'ignore', timeout: 10000 });
    return true;
  } catch {
    return false;
  }
}

/**
 * Create the private environment and install `spec` into it.
 * Removes the environment again and throws if any step fails.
 * @param {string} spec - e.g. "symfluence==0.11.0"
 * @param {string} [envDir]
 * @returns {string} The environment's Python
 */
function installIntoPrivateEnv(spec, envDir = PRIVATE_ENV_DIR) {
  // These redirect installs away from the environment we are creating.
  const env = { ...process.env };
  for (const key of ['UV_SYSTEM_PYTHON', 'PIP_USER', 'PIP_TARGET', 'PIP_PREFIX']) delete env[key];
  const run = (exe, args) => execFileSync(exe, args, { stdio: 'inherit', timeout: 600000, env });

  removePrivateEnv(envDir);
  try {
    const python = envPython(envDir);
    if (hasUv()) {
      // uv downloads a supported Python if the machine has none.
      // --seed adds pip, so extras can be installed without uv later on.
      run('uv', ['venv', '--seed', '--python', PYTHON_RANGE, envDir]);
      run('uv', ['pip', 'install', '--python', python, spec]);
    } else {
      const base = findSupportedPython();
      if (!base) {
        throw new Error(`no uv and no supported Python (${PYTHON_RANGE}) found`);
      }
      run(base.exe, [...base.args, '-m', 'venv', envDir]);
      run(python, ['-m', 'pip', 'install', spec]);
    }
    return python;
  } catch (err) {
    removePrivateEnv(envDir);
    throw err;
  }
}

module.exports = {
  PRIVATE_ENV_DIR,
  PYTHON_RANGE,
  PYTHON_VERSIONS,
  installIntoPrivateEnv,
  privatePython,
  pythonCandidates,
  removePrivateEnv,
};
