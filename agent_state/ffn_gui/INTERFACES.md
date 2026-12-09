# FFN Observatory GUI: interface contracts (version 1, leader-owned)

Lanes build against this file and `tools/ffn_observatory/gui/registry.py`. Changing either needs a request in
`REQUESTS.md`; the leader bumps the version here.

## 1. Python modules and ownership
| Module | Lane | Contract |
|---|---|---|
| `gui/registry.py` | leader | frozen dataclasses, `validate_action_definition`, `validate_parameter_values`, `build_argv_list`, `action_to_public_dict` |
| `gui/actions_runs.py` `actions_research_a.py` `actions_research_b.py` `actions_setup.py` | C, D, E, F | each exports `ACTIONS: tuple[ActionDefinition, ...]` |
| `gui/registry_loader.py` | A | `load_all_actions() -> dict[str, ActionDefinition]`: imports the four `actions_*` modules, calls `validate_action_definition` on each, raises on duplicate `action_id` |
| `gui/fs_sandbox.py` | A | `class RepositorySandbox` implementing `SandboxPolicy` (see section 4) |
| `gui/security.py` | A | token, Host/Origin checks |
| `gui/jobs.py` | A | `JobManager` (section 3) |
| `gui/environment.py` | F | `collect_environment_report() -> dict` (doctor, section 2 `/api/environment`) |
| `gui/runners/<name>.py` | C, D, E, F | thin `python -m tools.ffn_observatory.gui.runners.<name>` wrappers for library-only features; argparse; print machine-readable result to stdout; exit 2 on error with a one-line message on stderr |
Action `base_argv` starts with `("-m", "<module>", ...)`; the job runner prepends the repo `.venv/bin/python` (fallback `sys.executable`) and sets `PYTHONPATH` to the repo root.
Action id format `<area>.<name>`; `satisfies_capability_ids` lists COVERAGE.json ids. One action may satisfy several capabilities (e.g. a form with a subcommand enum) but every CLI flag of a satisfied `cli:` capability must appear as a `cli_flag` on that action (parity test, flag level). Library-only capabilities are satisfied through a runner action whose `satisfies_capability_ids` contains `library:<module>` and the related `feature:<id>` entries.

## 2. HTTP API v2 (all JSON, UTF-8)
Existing GET routes are frozen (byte-compatible). New routes below. Error envelope for every non-2xx: `{"error": "<what failed, why, what to do>", "parameter": "<name or null>", "code": "<snake_case>"}`.
Auth: header `X-Observatory-Token: <session token>` required on every route below except `GET /api/health`, `GET /` and static files. `Host` must be `127.0.0.1:<port>` or `localhost:<port>` on ALL routes (403 otherwise). `Origin`, when present on any request, must be `http://127.0.0.1:<port>` or `http://localhost:<port>` (403 otherwise). POST bodies: `Content-Type: application/json` only (415 otherwise), max 1 MiB (413). No CORS headers anywhere.
Token delivery: `GET /` injects `<meta name="observatory-session-token" content="...">` (only after the Host/Origin checks); `api.js` reads it and sends the header. `create_server(run_path, host="127.0.0.1", port=8000, *, repository_root=None, session_token=None)`; a `None` token means "generate 32 random bytes, hex". Host other than loopback raises unless `ALLOW_LAN_BIND=yes` appears in `agent_state/ffn_gui/DECISIONS.md` (human line).
Static files: any file under `viewer/` is served at its relative path (`/app.js`, `/components/x.js`, `/pages/x.js`) for extensions `.js .css .svg .png .ico .json`; never `node_modules`, `package*.json`, `tsconfig.json`, `*.d.ts`. `/viewer.js` and `/viewer.css` stay served with their current content type and keep their current markers ("WebGL unavailable", "--acid"). MIME for `.js` is `text/javascript; charset=utf-8`.

| Route | Request | Response |
|---|---|---|
| `GET /api/actions` | | `{"actions": [action_to_public_dict...], "categories": [...]}` |
| `POST /api/jobs` | `{"action_id", "parameters": {...}, "confirmed": bool, "rerun_of": job_id?}` | 201 `JobRecord`; 400 parameter errors; 409 `needs_confirmation` (when `requires_confirmation` and not `confirmed`; body has `confirmation_text`); 409 `resource_busy`; 404 unknown action |
| `GET /api/jobs?state=&action_id=&limit=` | | `{"jobs": [JobRecord...]}` newest first |
| `GET /api/jobs/<id>` | | `JobRecord` |
| `GET /api/jobs/<id>/log?after_line=N&stream=stdout|stderr|both` | | `{"lines": [{"line_number", "stream", "text"}], "next_after_line": N}` (polling fallback) |
| `GET /api/jobs/<id>/events` | optional `Last-Event-ID` | `text/event-stream`: `event: log` data `{"line_number","stream","text"}`; `event: state` data `JobRecord`; `event: heartbeat` every 15 s; stream ends after the terminal state event. Event ids are monotonic per job. |
| `POST /api/jobs/<id>/cancel` | `{}` | `JobRecord` (SIGTERM, SIGKILL after 5 s) |
| `GET /api/fs/list?path=` | | `{"path", "entries": [{"name","kind":"file|directory","size_bytes","modified_at_utc","extension"}]}`; hides `eclipse_private`, dotfiles other than `.gitignore`, never follows a symlink out of allowed roots |
| `GET /api/fs/read?path=` | | file bytes with proper MIME. Extension allowlist `json jsonl csv md txt log png svg`, cap 5 MiB (413 beyond) |
| `POST /api/fs/mkdir` | `{"path"}` | 201 `{"status":"created","path"}`; makes ONE new folder strictly inside `build/` (parent must exist); 403 outside build/ or denied names, 409 already exists, 400 parent missing. Used by the "New folder" control on output fields |
| `GET /api/environment` | | `{"checks": [{"check_id","title","status":"ok|warning|failed","detail","fix_action_id": str|null,"fix_text": str|null}], "generated_at_utc"}` |
| `GET /api/server/state` | | `{"active_run_path", "repository_root_name", "port", "pid", "started_at_utc"}` |
| `POST /api/server/switch-run` | `{"run_path"}` | `{"active_run_path", "runs": [...]}`; existing `/api/runs` then reflects the new root immediately |
| `POST /api/server/shutdown` | `{}` | `{"status":"shutting_down"}`; cancels running jobs (SIGTERM) then stops; Quit button uses this |

### JobRecord
```
{"job_id", "action_id", "title", "state": "queued|running|succeeded|failed|cancelled|interrupted",
 "argv_display": [str...], "parameters": {...validated, absolute paths shown repo-relative...},
 "created_at_utc", "started_at_utc", "finished_at_utc", "elapsed_seconds", "exit_code",
 "last_log_line", "stdout_line_count", "stderr_line_count", "error_message",
 "side_effect_class", "result": null | {"renderer","parsed": any,"artifacts":[{"label","path","kind"}]},
 "rerun_of"}
```
Persistence: `build/ffn_observatory/gui_jobs/<job_id>/{job.json,stdout.log,stderr.log}` (log lines append-only, atomic job.json rewrite). Startup reconciliation marks any `running`/`queued` job whose process is gone as `interrupted`. Concurrency: default 2 compute jobs (`long_compute`/`long_running`), unlimited read-only; `exclusive_resource` allows one running job per name. Environment passed to child: allowlist `PATH HOME LANG LC_ALL TMPDIR PYTHONPATH PYTORCH_ENABLE_MPS_FALLBACK`. Log lines longer than 8 KiB are truncated with a marker. Logs are rendered by the page as text (never HTML).

## 3. Job manager (Python)
`JobManager(repository_root, registry: dict[str, ActionDefinition], sandbox, maximum_compute_jobs=2)`:
`submit(action_id, raw_parameters, confirmed) -> JobRecord`, `get(job_id)`, `list(...)`, `cancel(job_id)`, `read_log(job_id, after_line, stream)`, `subscribe(job_id) -> iterator of events`, `reconcile_on_startup()`, `shutdown(cancel_running=True)`. Every failure is an explicit exception type with a user-facing message; no `except: pass`.

## 4. Sandbox
`RepositorySandbox(repository_root, extra_allowed_roots=())`. Roots = real path of the repo root plus real paths of the shared-asset links (`.venv third_party CEdev datasets` and `build/*` symlinks, D029) plus `extra_allowed_roots` from `build/ffn_observatory/gui_config.json` (written by the Setup page). Everything uses `Path.resolve()` (symlinks followed) and must stay under a root; `eclipse_private` and any path component named `.git` are always denied; `agent_state/` is read-only for every kind except none (no output may be placed there). New outputs must be under `<repo>/build/` and must not exist (CLI refuses existing run directories anyway). `resolve_run_directory` additionally requires a manifest + database file.

## 5. Frontend (plain JS ES modules, no bundler; types in `tools/ffn_observatory/viewer/gui-contract.d.ts`)
- `index.html` is the shell (left nav + top bar + `<main id="page-root">` + toast region with `aria-live="polite"`). Bare `/` with no hash renders **Explore** (existing tests depend on that); `observatory.sh` opens `/#/home`.
- Hash routes: `#/home #/explore #/runs #/prompt-lab #/research #/research/<group> #/experiments #/jobs #/jobs/<id> #/setup #/guide`.
- Page module contract (`pages/<name>.js`): `export async function mountPage(pageRoot: HTMLElement, context: PageContext): Promise<() => void>`; the returned function is the unmount/cleanup. `PageContext = { api, router, toast, confirmAction, renderJobConsole, buildFormFromSchema, activeRunState }`.
- `api.js`: `fetchJson(path)`, `postJson(path, body)` (adds token), `listActions()`, `submitJob(actionId, parameters, confirmed)`, `fetchJob(id)`, `listJobs(filter)`, `cancelJob(id)`, `subscribeToJobEvents(id, onLog, onState) -> unsubscribe` (SSE with polling fallback, reattaches after reload), `listDirectory(path)`, `readTextFile(path)`.
- `components/form_from_schema.js`: `buildFormFromSchema(action, {onSubmit, initialValues}) -> HTMLElement`; one field per parameter by `kind`, `advanced` ones inside `<details>`; labels bound to inputs; inline errors from 400 `parameter`.
- `components/job_console.js`: `renderJobConsoleForJob(container, jobId) -> unsubscribe` (elapsed time, last line, Cancel, log pane inserted with `textContent`, state badges with text not just colour).
- `components/result_table.js`, `run_picker.js` (`createRunPicker(container, {onChange})`, uses `/api/runs`), `confirm_dialog.js` (`confirmAction({title, bodyText, confirmLabel}) -> Promise<boolean>`, `<dialog>` with focus trap), `toast.js` (`showToast(message, kind)`).
- All DOM text from logs/prompts/model output is inserted via `textContent`. No `innerHTML` with dynamic data.
- Generic action UI: `renderActionPanel(container, actionId)` (form + submit + console + result) lives in `components/action_panel.js` (lane B). Lanes C-F use it for every registry-driven action and write bespoke UI only where the plan says (Explore, playback, Prompt Lab, compare diff, gate verdicts).
- `viewer.js` stays the Explore implementation (exports `mountExplorePage`), `pages/explore.js` re-exports it. Existing tests `tests/test_ffn_observatory_viewer.py` and `tests/test_ffn_observatory_browser.py` must pass unmodified.
- `tsconfig.json` is changed once by lane B to include `**/*.js` and `gui-contract.d.ts`; `make -C tests viewer-check` must stay clean.

## 6. Guards
Guards run inside the wrapped CLIs/library code; the GUI adds no bypass. Registry rules: never expose a parameter that is not a flag of the underlying CLI; guarded actions list `guard_ids`; a refused action shows the CLI's stderr verbatim plus the guard id. Forbidden: any GUI code path that sets `X-Principal`, candidate ids or split hashes on its own, reads held-out split files via `/api/fs/read`, or deletes `eval_ledger`/hypothesis stamp files.

## 7. Labels
Result renderers show the label text found in output (`[host]`, `[host-int]`, `[CEmu]`, `[CEmu-standin-rom]`, `[device]`) next to every number group; they never add, drop or convert one.

## 8. DOM hooks that tests rely on (version 1.1; lane B implements in `action_panel.js`/`job_console.js`, other lanes must not break them)
- Every action panel root: `data-action-id="<action_id>"` containing the action title as a heading, one labelled control per parameter (`name="<parameter name>"`, advanced ones inside `<details>`), a submit button, and the job console below.
- Job console root: `data-job-id="<id>"`; state badge element `data-job-state="queued|running|succeeded|failed|cancelled|interrupted"` (text content equals the state word); log pane `data-job-log` (text only); Cancel button `data-job-cancel`; result region `data-job-result`.
- Confirmation dialog: `<dialog data-confirm-dialog>` with buttons `data-confirm-accept` / `data-confirm-cancel`.
- Page root: `<main id="page-root" data-page="home|explore|runs|prompt-lab|research|experiments|jobs|setup|guide">`.
- Run picker: `<select data-run-picker>`. Toasts: `[data-toast]` inside the `aria-live` region.
