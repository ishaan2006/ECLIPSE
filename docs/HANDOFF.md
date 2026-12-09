# ECLIPSE Stage 3 / ECLCHAT Agent Handoff

**Date:** 2026-12-06  
**Repository:** `~/TIG1` (`/Users/ishaandixit/tig1`)  
**Current Branch:** `s3-cas-headroom`  
**HEAD Commit:** `89033ec` (`S3-CAS: record measured RAM headroom of the overlay build`)  
**Working Tree:** Clean (no uncommitted tracked changes)

---

## 1. Where Things Stand Right Now

### Recent Commits (`s3-cas-headroom` over `s3-eclchat-stackfix-speedup`)
- `89033ec` — `S3-CAS: record measured RAM headroom of the overlay build` (69,000 B filler OK, 70,000 B fails `[CEmu-ti84ce-os5.8.2]`)
- `fc91d1e` — `S3-CAS: computed CAS engine, run from VRAM as an overlay` (links computed CAS at `0xD40000`, packs into archived `ECLCAS0`/`ECLCAS1`, shrinks `ECLCHAT` image to 83,078 B with no split parts, 11/11 CEmu cases pass `[CEmu-ti84ce-os5.8.2]`)
- `3f65063` — `S3-CAS: WIP computed CAS core (exact canonical expressions, parser, printer)`
- `cf5d116` — `S3-HEADROOM: drop table answers and unused CAS features (-28,265 bytes)`
- `0577673` (`s3-eclchat-stackfix-speedup`) — `S3-T24: --max-new-tokens option for the host tool-set evaluator`
- `91f6f9f` — `S3-T24: remove normal (NORM) chat mode; [MODE] toggles STE and STEP`
- `d12c67a` — `S3-T24: fix apparent freeze after long CAS result (poll CLEAR, skip long feed-back)`
- `70f4296` — `S3-T24: fix ERROR: MEMORY on device, new default prompts`

### Important: Upload Bundles Need Rebuilding for `s3-cas-headroom`
The existing upload folders (`build/ECLCHAT_UPLOAD/` and `build/stage3_device_bundle/`) were built on **2026-12-04 ~03:20** from `s3-eclchat-stackfix-speedup` and **do not include** the `s3-cas-headroom` VRAM CAS overlay (`ECLCAS0.8xv`, `ECLCAS1.8xv`) or the smaller unsplit `ECLCHAT.8xp`.

Before handing off to the owner for `H014` (real calculator test), rebuild the device binary and repackage `build/stage3_device_bundle/` (see Section 4).

### Verified Model & Eval Metrics (`build/S3-T24/`, `[host]` / `[host-int]`)
The fast 160-width student checkpoint (`build/S3-T24/student_fast_tool.pt`, 5.2 MB; integer export `build/S3-T24/student_fast_tool_int/`) and teacher (`build/S3-T24/teacher_tool.pt`, 88 MB) were evaluated on host:
- `build/S3-T24/test_v4_fast_report.json` (fast student):
  - `overall`: `0.7888`
  - `overall_feasible`: `0.8174`
  - `translation_exact`: `0.8273`
  - `refusal_recall`: `0.8846`
  - `false_refusals`: `0.0161`
- `build/S3-T24/test_v4_fast_th_report.json` (teacher / thinking):
  - `overall`: `0.9019`, `overall_feasible`: `0.9187`, `translation_exact`: `0.9578`, `refusal_recall`: `0.9615`, `false_refusals`: `0.0060`
- `build/S3-T24/cas_linalg_eval_report.json`: `19/30` (`0.633`)
- `build/S3-T24/unseen_eval_report.json`: `42/60` (`0.700` — `v1: 12/15`, `cas: 6/15`, `linalg: 13/16`, `numchem: 3/4`, `word: 4/5`, `chat: 4/5`)

### Verified Test & Build Baseline
- `make -C tests fast` passed on `s3-eclchat-stackfix-speedup` (`2620 passed, 10 skipped, 112 deselected, 1 xfailed`) and after `fc91d1e` (`2613 passed`).
- `tools/eclemu/eclemu` passes all 11 CAS overlay commands in `tools/eclemu/examples/cas_overlay_commands.txt` `[CEmu-ti84ce-os5.8.2]`.
- `make -C tests emulator` has legacy timeout issues on 26 older tests because `eclipse_private/calculator.rom` is OS 5.8.2 (requires `eclipse_private/cemu_state_headless_artifice.ce` via `eclemu` rather than bare OS 5.3 assumptions).

---

## 2. Remaining Work (Ordered Priority)

### 1. Rebuild & Package Device Bundle for `s3-cas-headroom` (`S3-T25` refresh)
- Rebuild `calc/infer_stage3_chat` (`make` and `make ECLIPSE_DEVICE=1`) with `CEdev/bin` on `PATH`.
- Run `.venv/bin/python tools/package_stage3_device_bundle.py` to regenerate `build/stage3_device_bundle/` with the new `ECLCHAT.8xp`, `ECLCAS0.8xv`, `ECLCAS1.8xv`, `S3W00..S3W12.8xv`, `S3ACO.8xv`, `S3TAB.8xv`, `S3TKN.8xv`.
- Sync `build/ECLCHAT_UPLOAD/` (and update `UPLOAD_INSTRUCTIONS.txt` if needed so it lists `ECLCAS0`/`ECLCAS1` and removes references to split `ECLCHAT.8xp.0/1.8xv` if no longer split).
- Smoke-test the freshly built `ECLCHAT.8xp` + `ECLCAS*.8xv` in `tools/eclemu/eclemu` with `eclipse_private/cemu_state_headless_artifice.ce`.

### 2. `S3-T23`: E036 Gate G6 (`[CEmu-standin-rom]` / `[CEmu-ti84ce-os5.8.2]`)
- Open in `agent_state/TASKS.json` (`todo`).
- Requirement (`docs/STAGE3_RUNBOOK.md`): 32 tokens identical to the host integer reference over 3 runs, and at most 1 s per token, or honestly record Gate G6 pass/fail with measured per-token timing and any applied speedups.

### 3. `S3-T24` Status Sync in `agent_state/TASKS.json`
- `S3-T24` is still marked `todo` in `agent_state/TASKS.json` even though end-to-end chatbot + CAS overlay runs in `eclemu` have already been completed and `agent_state/STAGE3_PROGRESS.md` lists it. Verify the exact scripted end-to-end transcript (including `<calc>`, name-recall, and style switch `[MODE]`) matches host integer reference bit-exact, record the artifact/log, and update `TASKS.json` to `done`.

### 4. `S3-T26`: Stage 3 Write-up Draft (`docs/STAGE3_RESULTS.md`)
- Open in `agent_state/TASKS.json` (`todo`).
- Document what was built, every number with its required label (`[host]`, `[host-int]`, `[CEmu-standin-rom]`, `[CEmu-ti84ce-os5.8.2]`), comparisons with E037 and prior art, and clearly mark physical calculator results as unverified until `H014` returns.

### 5. `S3-T27` / `H014`: Physical Calculator Run (`blocked_on_human`)
- Owner transfers the refreshed bundle (`ECLCHAT.8xp` to RAM, all `.8xv` including `ECLCAS0`/`ECLCAS1` to Archive, `libload.8xv` + `fileioc.8xv` if missing), runs via `arTIfiCE`, tests `2+2`, CAS commands, and exports `ECLRES.8xv` if present.
- Note: `docs/device_build_regression.md` records an earlier apparent freeze at `GEN 51/75` (fixed in `d12c67a` by polling `CLEAR` and skipping long feed-back, and further improved by the VRAM CAS overlay).

### 6. Branch Integration & Cleanup
- Merge `s3-cas-headroom` cleanly into `main` once `make -C tests fast` and `eclemu` verification pass on the final state.
- Optional / lower-priority `todo` items in `agent_state/TASKS.json`:
  - `TECHDEBT-FFN-TRACE`: Integrate per-token trace capture into `stage3-sequence` observatory adapter
  - `TECHDEBT-ATTN-OBSERVATORY`: Expose official attention head capture port in observatory adapter
  - `E045`: Varied digit-length arithmetic data experiment (`blocked_on_human`)

---

## 3. Environment & Essential Commands

Always run from `/Users/ishaandixit/tig1`:

```sh
# Toolchain & Python
export PATH="$PWD/CEdev/bin:$PATH"
.venv/bin/python --version
```

```sh
# Fast unit/reference test suite (must pass before & after every merge to main)
make -C tests fast

# Lint
.venv/bin/ruff check
```

```sh
# Build ECLCHAT (emulator + device) and CAS overlay
make -C calc/infer_stage3_chat
make -C calc/infer_stage3_chat ECLIPSE_DEVICE=1

# Package device bundle
.venv/bin/python tools/package_stage3_device_bundle.py
```

```sh
# Headless CEmu verification via eclemu (OS 5.8.2 arTIfiCE state)
./tools/eclemu/eclemu \
  --state eclipse_private/cemu_state_headless_artifice.ce \
  --syms tools/eclemu/ECLCHAT.syms \
  --script tools/eclemu/examples/cas_overlay_commands.txt
```
*(Rebuild `tools/eclemu/ECLCHAT.syms` with `python3 tools/eclemu/map2syms.py calc/infer_stage3_chat/bin/ECLCHAT.map calc/infer_stage3_chat/bin/ECLCHAT.obj > tools/eclemu/ECLCHAT.syms` whenever `ECLCHAT` is rebuilt.)*

---

## 4. Non-Negotiable Rules (`AGENTS.md`)

1. **Label every result:** `[host]`, `[host-int]`, `[CEmu-standin-rom]`, `[CEmu-ti84ce-os5.8.2]`, `[device]`. Never claim anything runs on the physical device unless `H014` has been executed and returned.
2. **Bit-exactness:** Calculator model output must match the Python integer reference byte-for-byte.
3. **Never commit secrets or binaries:** Never commit ROMs, TI OS files, `.8eu/.8cu/.b84/.b83/.8xv/.8xp`, datasets, checkpoints, or model weights (`git status` before every commit).
4. **Git hygiene:** Local commits only (**never push**). Format: `<TASK_ID>: <what changed>` plus `Verified: <level>`. **No** `Co-Authored-By`, `Claude-Session`, or `Generated with` trailers.
5. **State tracking:** Update `agent_state/STAGE3_PROGRESS.md` (<= 80 lines), `agent_state/TASKS.json`, `agent_state/LOG.md`, and `docs/DISCOVERIES.md` as tasks complete.
6. **Stay inside `~/TIG1`:** Only write inside `/Users/ishaandixit/tig1` (plus `~/.cache` and `/tmp/eclipse_chatgen`).
