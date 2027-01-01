// Runs overfit-audit in a separate thread, so the page stays usable while it works.
// try.js puts its own Pyodide address into this file and starts it as a module.

const PYODIDE = "@PYODIDE@";
const FOLDER = "/home/pyodide/files";

function say(text) {
  postMessage({ kind: "status", text });
}

async function start() {
  say("Loading Python for the browser (about 10 MB, only the first time) ...");
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const python = await loadPyodide({ indexURL: PYODIDE });
  // One package per call: loadPackage reports the whole list as a single batch,
  // so only a package loaded on its own gives the visitor a line per arrival.
  const packages = ["numpy", "scipy", "pandas", "micropip"];
  for (const [index, name] of packages.entries()) {
    say(`Loading NumPy, SciPy and pandas: ${name} (${index + 1} of ${packages.length}, about 30 MB in all, only the first time) ...`);
    await python.loadPackage(name);
  }
  say("Fetching overfit-audit from PyPI and starting it (the first import is the slow part) ...");
  await python.runPythonAsync(`
import micropip
await micropip.install("overfit-audit")

import contextlib, io, os
import overfit_audit
from overfit_audit.cli import main

def run(arguments):
    """Run the command line program and return its exit code and everything it printed."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(arguments)
        except SystemExit as stop:  # argparse leaves this way
            code = stop.code
    return code, out.getvalue(), err.getvalue()

os.makedirs("${FOLDER}", exist_ok=True)
os.chdir("${FOLDER}")
`);
  return python;
}

let ready;

onmessage = async ({ data }) => {
  try {
    ready ??= start();
    const python = await ready;
    const run = python.globals.get("run");
    const version = python.runPython("overfit_audit.__version__");
    const call = (list) => {
      const result = run(python.toPy(list));
      const [code, out, err] = result.toJs();
      result.destroy();
      return { code, out, err };
    };
    const path = `${FOLDER}/${data.name}`;
    let example = null;
    if (data.bytes) {
      python.FS.writeFile(path, new Uint8Array(data.bytes));
    } else {
      if (python.FS.analyzePath(path).exists) python.FS.unlink(path);
      const written = call(["example", data.name]);
      if (written.code !== 0) throw new Error(written.err);
      example = python.FS.readFile(path);
    }
    say("Calculating ...");
    const answer = call(["audit", ...data.options, "--", data.name]);
    python.FS.unlink(path);
    postMessage({ kind: "answer", version, example, ...answer });
  } catch (error) {
    postMessage({ kind: "failed", text: String(error?.message ?? error) });
  }
};
