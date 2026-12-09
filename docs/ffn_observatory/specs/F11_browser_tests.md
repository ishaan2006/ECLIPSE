# F11: real-browser viewer tests and API/database numeric agreement

Status of this document: implementation record for the F11 task. Labels: every number is `[host]` (CPU, synthetic
fixture). Nothing here is measured on a calculator, and no result is described as running on the calculator.

## What is tested, and how

| Layer | File | Runs in `fast`? | What it proves |
| --- | --- | --- | --- |
| Numeric API vs database | `tests/test_ffn_observatory_api_db_agreement.py` | yes | Every bank and neuron the API returns equals an independent `sqlite3`/`json` read of the saved run. Negative cases: a perturbed API count, a corrupted database copy, and a null turned into 0 are each detected. |
| Real browser | `tests/test_ffn_observatory_browser.py` (marker `browser`) | no (`make -C tests browser`, about 25 s) | The viewer, served by the real `serve` CLI, renders the run, banks, table, heatmap, 3D or documented fallback, filters, keyboard selection, exports, and error states, checked against the database. |
| Shared fixture and truth reader | `tests/ffn_f11_support.py` | (imported) | Builds the synthetic Stage3-shaped run through `python -m tools.ffn_observatory collect`, and reads truth without any observatory code. |
| JavaScript type check | `tools/ffn_observatory/viewer` (`make -C tests viewer-check`) | no | `tsc --checkJs` over `viewer.js` with a pinned TypeScript (lockfile committed). DOM lookups are typed `any` on purpose. |

The fixture (`FIXTURE_SEED = 6`, four routed experts, top-1 routing, three samples) is chosen so that `layer:0/routed:2`
has zero opportunities (an unobserved bank), the other routed banks and the anchor are observed, and some neurons
have a real zero moment. Seeds 0-13 were scanned through the CLI to find it.

## Viewer behaviour fixed in this task (each has a test that fails on the old viewer)

1. The three.js import was static. With the CDN unreachable the whole module failed, so the table and heatmap were
   lost. It is now a dynamic import; the 2D views never depend on it. `body[data-three-state]` reports
   `loading`, `ready` or `fallback`.
2. `#scene{display:block}` overrode the `hidden` attribute, so the empty WebGL canvas stayed visible in fallback
   mode. A global `[hidden]{display:none!important}` rule fixes it.
3. A bank with zero bank opportunities was drawn as real zeros (activation count `0`, gray-free heatmap cells). It is
   now "unobserved" in the table, summary, details and heatmap (gray cells).
4. A null for a field that was not captured displayed as "unobserved". It now displays "unavailable"; a null rate
   with zero opportunities still displays "unobserved".
5. After a failed bank request the previous bank's numbers stayed on screen. The table, heatmap and 3D bars are now
   cleared and the status reads "Data unavailable".
6. The WebGL-unavailable message was overwritten by the run status. It has its own note element.
7. `selectEntry` read the implicit global `event`; a 3D click highlighted the canvas. The row is now passed explicitly.
8. Heatmap labels went through `Number()`, losing digits above 2^53. Labels now use the decimal string from the API.
9. An empty run root displayed "API unavailable". It now displays "No saved runs".
10. Added a table filter (all, activated, not activated) with an explicit empty state, and "N of M neurons shown".

## Decisions

- Playwright 1.65.1 and greenlet 3.5.6 pinned in `requirements-observatory.txt`. Chromium 158 is installed through
  `playwright install chromium`.
- `fast` now excludes the `browser` marker (`-m "not emulator and not browser"`). Its host-only semantics are otherwise
  unchanged. The browser file takes about 25 s, above the 15 s limit for `fast`.
- The browser tests start the real `serve` CLI process on a free port. The 3D assertion accepts either a WebGL canvas or
  the documented fallback; the fallback path is also tested with the CDN blocked.
- The real-checkpoint test is skipped unless `FFN_F11_REAL_RUN` is set (see the blocker below).
- The type check uses an ambient declaration for the CDN URL and types DOM lookups as `any`.

## Real checkpoint: blocked on a loader rule (not fixed here)

`build/S3-T19b/student_best.pt` cannot be collected through the CLI. `runner.load_stage3_model` refuses it with
`embeds a different architecture than the explicit config: ['copy_operator_scalar']`. The check compares every key of
`Stage3Config.to_dict()`. `copy_operator_scalar` was added after this checkpoint was trained, so the checkpoint's
embedded config has no such key. History shows the constant was hard-coded as `* 1.5` before commit `fa57aac`, and
the field default is 1.5. Fixing this means changing the key-presence rule in `runner.py`, which is outside this task's
MAY EDIT list. That change needs the leader's approval. The real-run screenshots are therefore not produced.

## State transitions (catalog entries for `state_transitions.json`)

```json
[
  {"entity": "UI", "transition": "3D view: loading -> ready", "trigger": "viewer.js initialize3d: dynamic import of three.js and WebGLRenderer creation succeed", "guard": "module resolves and a WebGL context is created", "durable_side_effects": "none (in-page only); body[data-three-state]=ready", "retry_idempotency": "a reload retries the import; no server state", "cancellation_timeout": "none", "recovery": "failure moves to fallback", "user_visible": "3D canvas shown; webgl-note hidden; bars drawn for the current bank", "tests": ["tests/test_ffn_observatory_browser.py::test_selected_bank_renders_table_heatmap_and_3d_or_documented_fallback"], "features": ["F09", "F11"]},
  {"entity": "UI", "transition": "3D view: loading -> fallback", "trigger": "the three.js import rejects (CDN unreachable) or WebGL creation throws", "guard": "exception caught in initialize3d", "durable_side_effects": "none; body[data-three-state]=fallback", "retry_idempotency": "no retry in-page; reload retries", "cancellation_timeout": "none", "recovery": "2D heatmap and table keep working", "user_visible": "webgl-note: 'WebGL unavailable'; canvas and reset button disabled", "tests": ["tests/test_ffn_observatory_browser.py::test_unsupported_view_fallback_keeps_2d_inspection_working_without_cdn"], "features": ["F10", "F11"]},
  {"entity": "UI", "transition": "bank: loaded -> unobserved (bank_opportunities = 0)", "trigger": "GET /api/runs/{id}/banks/{bank} with bank_opportunities '0'", "guard": "exact string '0' from the API", "durable_side_effects": "none", "retry_idempotency": "read-only", "cancellation_timeout": "none", "recovery": "selecting an observed bank re-renders", "user_visible": "summary says 'Bank unobserved'; counts and moments read 'unobserved'; heatmap cells gray", "tests": ["tests/test_ffn_observatory_browser.py::test_unobserved_bank_shows_unobserved_not_zero_and_gray_heatmap"], "features": ["F10", "F11"]},
  {"entity": "UI", "transition": "table: rows -> empty-filter", "trigger": "Table filter set to 'activated' on an unobserved bank (or no row matches)", "guard": "visible row count is 0", "durable_side_effects": "none", "retry_idempotency": "filter change re-renders", "cancellation_timeout": "none", "recovery": "choose 'All neurons'", "user_visible": "one explanatory row: 'Bank unobserved...' or 'No neurons match this filter.'", "tests": ["tests/test_ffn_observatory_browser.py::test_empty_filter_state_on_unobserved_bank_is_explained_not_blank"], "features": ["F10", "F11"]},
  {"entity": "Field", "transition": "statistic: captured -> missing-capture (null)", "trigger": "API returns null for an optional counter whose stage capability is absent", "guard": "value is null, not 0", "durable_side_effects": "none", "retry_idempotency": "read-only", "cancellation_timeout": "none", "recovery": "not applicable (the value is not captured)", "user_visible": "table cell 'unavailable'", "tests": ["tests/test_ffn_observatory_browser.py::test_missing_capture_renders_unavailable_not_zero", "tests/test_ffn_observatory_api_db_agreement.py::test_negative_null_turned_into_zero_is_detected"], "features": ["F08", "F11"]},
  {"entity": "Cache/query", "transition": "bank view: loaded -> error (API unreachable or non-2xx)", "trigger": "fetch rejects after the server stops, or returns non-2xx", "guard": "exception in loadBank", "durable_side_effects": "none; in-page table, heatmap and 3D bars cleared", "retry_idempotency": "selecting a bank retries", "cancellation_timeout": "browser fetch timeout (browser default)", "recovery": "a later bank selection reloads when the API is back", "user_visible": "status 'Data unavailable', summary 'Unable to load bank: ...', table empty", "tests": ["tests/test_ffn_observatory_browser.py::test_error_state_after_server_stops_clears_stale_numbers"], "features": ["F09", "F10", "F11"]},
  {"entity": "Export/bundle", "transition": "export link: requested -> served (API CSV)", "trigger": "user follows a 'Download neuron CSV' link", "guard": "run id is percent-encoded in the href", "durable_side_effects": "none (read-only)", "retry_idempotency": "idempotent GET", "cancellation_timeout": "none", "recovery": "re-download", "user_visible": "CSV with one row per neuron of every bank", "tests": ["tests/test_ffn_observatory_browser.py::test_exports_are_linked_and_serve_the_same_neuron_count"], "features": ["F08", "F10", "F11"]}
]
```

`not_covered` (no F11 test): the run list shown as empty (`/api/runs` returns `[]`); recovery from the error state
without a page reload after the server restarts; a run whose status is `failed` shown in the viewer; WebGL context loss.
Also observed and not fixed (outside this task's MAY EDIT list): collection of some synthetic seeds fails with
`zero-size array to reduction operation minimum` in the reducer and leaves the run `failed`
(seed 0, four experts, top-1, three samples, batch size 2). That is a collection bug, not a viewer bug.

## Screenshots

`build/ffn_observatory/screenshots/` (gitignored): `desktop_observed_bank.png`, `desktop_unobserved_bank.png`,
`desktop_empty_filter_state.png`, `error_state_server_stopped.png`, `fallback_2d_without_webgl.png`,
`phone_width_observed_bank.png`. They are synthetic-fixture screenshots, `[host]`.
