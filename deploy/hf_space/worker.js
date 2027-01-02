/* Classic Web Worker running MicroSQL-LM-4.0M-INT8-v2 in-browser via Pyodide + NumPy. */
"use strict";

const PYODIDE_VERSION = "v0.27.4";
const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/${PYODIDE_VERSION}/full/`;
const HF_REPO_ID = "daoud88/MicroSQL-LLM";
const HF_BASE = `https://huggingface.co/${HF_REPO_ID}/resolve/main/`;

const MODEL_FILES = [
  { path: "config.json", dest: "/workspace/models/config.json", binary: false },
  { path: "tokenizer.json", dest: "/workspace/models/tokenizer.json", binary: false },
  { path: "micro_sql_llm.npz", dest: "/workspace/models/micro_sql_llm.npz", binary: true },
];

const RUNTIME_FILES = [
  "micro_llm/__init__.py",
  "micro_llm/config.py",
  "micro_llm/constrained_decoding.py",
  "micro_llm/context_pack.py",
  "micro_llm/hard_mining.py",
  "micro_llm/tokenizer.py",
  "micro_llm/inference.py",
  "micro_llm/repair.py",
  "micro_llm/service.py",
  "micro_llm/workflows.py",
  "micro_llm/sdk.py",
  "sql_engine/__init__.py",
  "sql_engine/dialects.py",
  "sql_engine/formatter.py",
  "sql_engine/generator.py",
  "sql_engine/lexer.py",
  "sql_engine/masking.py",
  "sql_engine/optimizer.py",
  "sql_engine/oracle_pack.py",
  "sql_engine/parser.py",
  "sql_engine/reviewer.py",
  "sql_engine/teradata_pack.py",
  "sql_engine/transpiler.py",
  "sql_engine/validator.py",
];

let pyodide = null;
let initPromise = null;

function postStatus(stage, message, progress) {
  self.postMessage({ type: "status", stage, message, progress });
}

function ensureDir(dirPath) {
  const parts = dirPath.split("/").filter(Boolean);
  let cur = "";
  for (const part of parts) {
    cur += "/" + part;
    try {
      pyodide.FS.mkdir(cur);
    } catch (_err) {
      // Directory already exists.
    }
  }
}

async function fetchRequired(url, binary) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  return binary ? new Uint8Array(await res.arrayBuffer()) : await res.text();
}

async function initialize() {
  const t0 = performance.now();
  postStatus("loading_pyodide", "Loading Pyodide WebAssembly runtime...", 12);
  importScripts(`${PYODIDE_BASE}pyodide.js`);
  pyodide = await loadPyodide({ indexURL: PYODIDE_BASE });

  postStatus("loading_numpy", "Loading NumPy package...", 35);
  await pyodide.loadPackage("numpy");

  postStatus("downloading_model", `Downloading MicroSQL-LM-4.0M-INT8-v2 (3.61 MB) from ${HF_REPO_ID}...`, 62);
  const downloads = [];

  downloads.push(
    fetchRequired("./space_runner.py", false).then((data) => ({
      dest: "/workspace/space_runner.py",
      data,
    }))
  );

  for (const item of MODEL_FILES) {
    downloads.push(
      fetchRequired(`${HF_BASE}${item.path}`, item.binary).then((data) => ({
        dest: item.dest,
        data,
      }))
    );
  }

  for (const rel of RUNTIME_FILES) {
    downloads.push(
      fetchRequired(`${HF_BASE}${rel}`, false).then((data) => ({
        dest: `/workspace/${rel}`,
        data,
      }))
    );
  }

  const downloaded = await Promise.all(downloads);

  postStatus("initializing", "Initializing pure-NumPy Transformer & AST engine...", 88);
  ensureDir("/workspace/models");
  ensureDir("/workspace/micro_llm");
  ensureDir("/workspace/sql_engine");

  for (const entry of downloaded) {
    pyodide.FS.writeFile(entry.dest, entry.data);
  }

  await pyodide.runPythonAsync(`
import sys
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import space_runner
from micro_llm.sdk import MicroSQLClient

_CLIENTS = {
    "hybrid": MicroSQLClient(model_dir="/workspace/models", mode="hybrid"),
}

def _get_client(mode: str):
    key = "neural" if mode == "neural" else "hybrid"
    if key not in _CLIENTS:
        _CLIENTS[key] = MicroSQLClient(model_dir="/workspace/models", mode=key)
    return _CLIENTS[key]
`);

  const loadSeconds = ((performance.now() - t0) / 1000).toFixed(1);
  postStatus("ready", `Ready in ${loadSeconds}s — running 100% locally in your browser`, 100);
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "init") {
    if (!initPromise) {
      initPromise = initialize().catch((err) => {
        initPromise = null;
        postStatus("error", `Failed to load model: ${err.message || err}`, 0);
      });
    }
    await initPromise;
    return;
  }

  if (msg.type === "run") {
    const reqId = msg.id;
    try {
      if (!initPromise) {
        initPromise = initialize();
      }
      await initPromise;

      pyodide.globals.set("_req_dialect", String(msg.dialect || "mssql"));
      pyodide.globals.set("_req_task", String(msg.task || "generate"));
      pyodide.globals.set("_req_prompt", String(msg.prompt || ""));
      pyodide.globals.set("_req_schema", String(msg.schema || ""));
      pyodide.globals.set("_req_mode", String(msg.mode || "hybrid"));

      const resultProxy = await pyodide.runPythonAsync(`
import json
_client = _get_client(_req_mode)
_sql, _validity, _latency = space_runner.run_task(
    dialect=_req_dialect,
    task=_req_task,
    prompt=_req_prompt,
    schema_text=_req_schema,
    client=_client,
)
json.dumps({"sql": _sql, "validity": _validity, "latency": _latency})
`);
      const parsed = JSON.parse(String(resultProxy));
      self.postMessage({
        type: "result",
        id: reqId,
        ok: true,
        sql: parsed.sql,
        validity: parsed.validity,
        latency: parsed.latency,
      });
    } catch (err) {
      self.postMessage({
        type: "result",
        id: reqId,
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    }
  }
};
