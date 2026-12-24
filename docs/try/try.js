// The page around worker.js. No framework, no build step.

// Update both together with a look at https://pyodide.org/en/stable/project/changelog.html.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const $ = (id) => document.getElementById(id);
const buttons = [$("example"), $("form").querySelector("button[type=submit]")];
let worker = null;
let exampleUrl = null;
let turn = 0; // goes up with every start and stop, so a stopped start does not go on

/** The worker for one start, or null when that start was stopped in the meantime. */
async function getWorker(mine) {
  if (worker) return worker;
  // Started from a blob, the worker has to follow the page's Content-Security-Policy.
  const code = await (await fetch("worker.js")).text();
  if (mine !== turn) return null;
  const url = URL.createObjectURL(
    new Blob([code.replace("@PYODIDE@", PYODIDE)], { type: "text/javascript" }),
  );
  worker = new Worker(url, { type: "module" });
  return worker;
}

function busy(on) {
  for (const button of buttons) button.disabled = on;
  $("stop").hidden = !on;
}

function status(text, failed = false) {
  $("status").textContent = text;
  $("status").classList.toggle("failed", failed);
}

function stop() {
  turn += 1;
  worker?.terminate();
  worker = null;
  busy(false);
}

/** Quote a word, only where it needs it. Double quotes also work in the Windows command prompt. */
function quoted(word) {
  if (/^[\w.,:=/-]+$/.test(word)) return word;
  return /["$`\\!%]/.test(word) ? `'${word.replaceAll("'", `'\\''`)}'` : `"${word}"`;
}

/** Show the program's own text. Only the parts that are tables keep their line width. */
function show(text) {
  const verdict = /^RESULT: (.)(.*)$/m.exec(text);
  $("verdict").textContent = verdict ? verdict[1].toUpperCase() + verdict[2] : "";
  $("verdict").hidden = !verdict;
  $("result").replaceChildren();
  text.split("\n\n").forEach((part, index) => {
    const block = document.createElement("pre");
    block.textContent = part;
    if (/^\|/.test(part) || /\S {3,}\S/.test(part)) {
      block.className = "table";
      block.tabIndex = 0; // it may scroll sideways, which has to work with the keyboard too
    }
    if (index) $("result").append("\n\n");
    $("result").append(block);
  });
  $("result").hidden = false;
}

/** Audit a file of the visitor, or the example when there is none. */
function audit(name, file, options) {
  const mine = (turn += 1);
  ask(mine, name, file, options).catch((error) => {
    if (mine !== turn) return; // a stopped start must not end the one after it
    stop();
    status(`The file could not be read, or this page is not complete: ${error.message}`, true);
  });
}

async function ask(mine, name, file, options) {
  $("answer").hidden = false;
  $("verdict").hidden = $("result").hidden = $("again").hidden = true;
  busy(true);
  status("Starting ...");
  $("answer-title").focus();
  const began = performance.now();
  const bytes = file && (await file.arrayBuffer());
  const current = await getWorker(mine);
  if (mine !== turn) return;
  current.onmessage = ({ data }) => {
    if (data.kind === "status") {
      status(data.text);
      return;
    }
    if (data.kind === "failed") {
      stop(); // the next try starts from the beginning
      status(`Python did not run: ${data.text}`, true);
      return;
    }
    busy(false);
    const seconds = Math.max(1, Math.round((performance.now() - began) / 1000));
    if (data.code === 0) {
      status(`Done with overfit-audit ${data.version} in ${seconds} s.`);
    } else {
      status("Nothing was audited. The reason:", true);
    }
    show([data.out, data.err].filter(Boolean).join("\n").trimEnd());
    const path = quoted(name.replace(/^-/, "./-")); // a leading dash would read as an option
    const command = ["overfit-audit", "audit", path, ...options.map(quoted)].join(" ");
    $("command").textContent = [
      "pip install overfit-audit",
      ...(file ? [] : [`overfit-audit example ${name}`]),
      command,
    ].join("\n");
    $("save-example").hidden = !data.example;
    if (data.example) {
      if (exampleUrl) URL.revokeObjectURL(exampleUrl);
      exampleUrl = URL.createObjectURL(new Blob([data.example], { type: "text/csv" }));
      $("example-file").href = exampleUrl;
    }
    $("again").hidden = data.code !== 0;
  };
  current.onerror = (event) => {
    stop();
    status(`Python did not run: ${event.message || "the browser refused to start it"}`, true);
  };
  current.postMessage({ name, bytes, options }, bytes ? [bytes] : []);
}

$("example").addEventListener("click", () => {
  audit("trials.csv", null, ["--periods-per-year", "252"]);
});

$("stop").addEventListener("click", () => {
  stop();
  status("Stopped.");
});

$("n-trials").addEventListener("input", () => {
  $("form").elements.tries.value = "more";
});

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = event.target.elements;
  const options = [];
  if (fields.tries.value === "more") {
    const tried = $("n-trials").value;
    if (!tried) {
      $("n-trials").focus();
      return;
    }
    options.push("--n-trials", tried);
    if (Number(tried) > 1) options.push("--sr-variance", "no-skill");
  }
  if (fields.values.value) options.push("--values", fields.values.value);
  if ($("periods").value) options.push("--periods-per-year", $("periods").value);
  if ($("output").value) options.push($("output").value);
  const file = $("file").files[0];
  audit(file.name, file, options);
});
