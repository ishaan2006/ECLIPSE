# HUMAN QUEUE

## H001 [ ] Read calculator facts (added 2026-11-10)
Why: decides which jailbreak and which hardware revision assumptions apply.
Steps:
1. Press [2nd] [+] then [1] About. Write the version number exactly (example 5.8.5.0074).
2. Read the last letter of the serial number on the back (revision).
3. Press [2nd] [+] then [2] and note free RAM and free archive (ARC).
4. Press [apps] and note whether "Inequalz" appears.
Success looks like: four values pasted below.
Result:

## H002 [ ] Install the jailbreak (added 2026-11-10)
Why: native programs cannot run without it.
Steps:
1. Follow https://yvantt.github.io/arTIfiCE/ for OS 5.8.5 (arTIfiCE v3, needs the Inequality Graphing app). Do NOT update the OS.
2. After build/HELLO.8xp exists, send it, run it, and report what the screen shows.
Result:

## H003 [ ] Create the emulator files (added 2026-11-10)
Why: the CEmu runner needs a jailbroken saved state.
Steps:
1. Open CEmu, use its ROM dump wizard, save to ~/eclipse_private/calculator.rom.
2. Load it, install the same arTIfiCE version into the emulated calculator, confirm an ASM program runs.
3. Save the emulation state as ~/eclipse_private/cemu_state_jailbroken.ce (check exact menu wording).
Result:

## H004 [ ] Disk space and overnight training (added 2026-11-10)
Steps:
1. Run `df -h ~` and paste the line.
2. Answer yes or no: may long training jobs run overnight on the Mac?
Result:

## H005 [ ] Install the calculator toolchain natively and start the agent loop (added 2026-11-10)
Why: the sandbox that bootstrapped this repo cannot run the calculator compiler. The agent loop must run on your Mac.
Steps:
1. In Terminal: `cd ~/TIG1`.
2. Download https://github.com/CE-Programming/toolchain/releases/download/v15.0/CEdev-macOS-arm.dmg, open it, follow the install instructions on https://ce-programming.github.io/toolchain/ .
3. Run `claude` once in ~/TIG1 to confirm it reads CLAUDE.md, then start `./run_eclipse_agent.sh` (stop with `touch STOP`).
Success looks like: `ez80-clang --version` prints a version.
Result:

## H006 [ ] Renew the Claude Code sign-in before 2026-11-16 (added 2026-11-10)
Why: the chained one-shot passes start with `claude -p`. The sign-in warning says it ends between 2026-11-16 and 2026-11-19, and the chain will stop after that.
Steps:
1. In Terminal: `cd ~/TIG1 && claude setup-token` (or `claude auth login`) and follow the prompt.
2. Check: `claude -p "reply with OK"` prints OK.
Success looks like: the check prints OK.
Result:

## H005 note (added 2026-11-10 by agent)
Agent check: `ez80-clang --version` prints clang 19.1.0 from ~/TIG1/CEdev/bin, and hello_world builds. Treated as satisfied; the human may mark [x].

## H007 [ ] Run the E001/E002/E003 benchmark programs on the physical calculator (needed by P1-T05) (added 2026-11-10, ready 2026-11-10)
Why: device timing and memory numbers are the final authority; the emulator numbers are labelled [CEmu-standin-rom] and only the device can confirm the real Python edition on OS 5.8.5.
STATUS: READY. Device builds are made and checked in CEmu (see docs/device_build_regression.md).
Files (all in ~/TIG1):
- Programs, send to RAM: calc/bench_hardware_profile/bin_device/HWPROF.8xp, calc/bench_microbenchmarks/bin_device/BENCHMIC.8xp, calc/bench_memory_regions/bin_device/BENCHMEM.8xp
- AppVar, send to ARCHIVE: build/E003/ECMEM.8xv
- LibLoad, send to ARCHIVE (all 10, required; the programs will not run without them): eclipse_private/libload_download/unzipped/clibs/*.8xv (fatdrvce, fileioc, fontlibc, graphx, keypadc, lcddrvce, libload, msddrvce, srldrvce, usbdrvce). Skip this if LibLoad is already installed and all ten are present in the archive.
Steps:
1. Connect the calculator with its USB cable. Open TI Connect CE.
2. Send the 10 LibLoad .8xv files and ECMEM.8xv to the ARCHIVE (choose Archive when asked).
3. Send HWPROF.8xp, BENCHMIC.8xp and BENCHMEM.8xp to RAM.
4. Run each program (prgm, choose the name, enter, enter). Wait for "DONE - press any key", then press a key.
5. Find the variable ECLRES in Calculator Explorer and drag it into ~/TIG1/inbox/. Repeat for each program, naming each copy after its program (for example ECLRES_HWPROF.8xv).
If a screen says "Need LibLoad" or "Library Missing", a LibLoad library is not in the archive: send the missing file from step 2 and run again.
Success looks like: three ECLRES files in ~/TIG1/inbox/.
Result:

## H008 [ ] Run the INT8 MNIST MLP program (MLPINF) on the physical calculator (needed by P2-T07) (added 2026-11-10, ready 2026-11-10)
Why: device timing and the 1000-image accuracy are the final authority; the emulator result is labelled [CEmu-standin-rom]. This run also checks the archive pointer rule (see docs/calculator_variable_names.md): the program stops with "archive payload offset mismatch" if the device differs.
STATUS: READY. Device build made: calc/infer_mnist_int8_mlp/bin_device/MLPINF.8xp (built with ECLIPSE_DEVICE=1).
Files (all in ~/TIG1):
- Program, send to RAM: calc/infer_mnist_int8_mlp/bin_device/MLPINF.8xp
- AppVars, send to ARCHIVE (7 files): build/P2-T04/MLPW.8xv, MLPI1.8xv, MLPI2.8xv, MLPI3.8xv, MLPI4.8xv, MLPLBL.8xv, MLPGOU.8xv
- LibLoad, send to ARCHIVE (all 10, required, same as H007): eclipse_private/libload_download/unzipped/clibs/*.8xv (fatdrvce, fileioc, fontlibc, graphx, keypadc, lcddrvce, libload, msddrvce, srldrvce, usbdrvce). Skip if already installed and all ten are archived.
Steps:
1. Connect the calculator with its USB cable. Open TI Connect CE.
2. Send the 10 LibLoad .8xv files and the 7 MLP AppVars to the ARCHIVE (choose Archive when asked).
3. Send MLPINF.8xp to RAM.
4. On the calculator press [prgm], choose MLPINF, press [enter] twice. The run takes about 5 minutes. Wait for "DONE - press any key" (or the first error line on screen), then press a key.
5. In TI Connect CE open Calculator Explorer, find the variable ECLRES and drag it into ~/TIG1/inbox/ as ECLRES_MLPINF.8xv.
Success looks like: ~/TIG1/inbox/ECLRES_MLPINF.8xv exists and the screen did not show "archive payload offset mismatch" or "MLPW appvar not found".
Paste back: the screen text if it is not DONE.
Result:

## H009 [ ] Run the logic gate network programs (LGNINF and LGNBIT) on the physical calculator (needed by P2-T07) (added 2026-11-10, ready 2026-11-10)
Why: device timing and the bit-exact check are the final authority; the emulator result is labelled [CEmu-standin-rom].
STATUS: READY. Device builds are in calc/infer_logic_gate_network/bin_device/ (LGNINF.8xp, then LGNBIT.8xp; the two are built one after the other).
Files (all in ~/TIG1):
- Programs, send to RAM (one at a time, each run separately): calc/infer_logic_gate_network/bin_device/LGNINF.8xp (byte variant, 3881 bytes) and calc/infer_logic_gate_network/bin_device/LGNBIT.8xp (bit-sliced variant, 5271 bytes).
- AppVars, send to ARCHIVE (6 files): build/P2-T06/LGNG01.8xv, LGNG02.8xv, LGNG03.8xv, LGNG04.8xv, LGNGIN.8xv, LGNGOU.8xv
- LibLoad, send to ARCHIVE (all 10, required, same as H007): eclipse_private/libload_download/unzipped/clibs/*.8xv. Skip if already archived.
Steps:
1. Connect the calculator with its USB cable. Open TI Connect CE.
2. Send the 10 LibLoad files and the 6 LGN AppVars to the ARCHIVE (choose Archive when asked).
3. Send LGNINF.8xp to RAM. On the calculator press [prgm], choose LGNINF, press [enter] twice. Wait for "DONE - press any key", then press a key.
4. In TI Connect CE open Calculator Explorer, find the variable ECLRES and drag it into ~/TIG1/inbox/ as ECLRES_LGNINF.8xv.
5. Send LGNBIT.8xp to RAM and repeat steps 3 and 4 with LGNBIT, saving the file as ECLRES_LGNBIT.8xv.
Success looks like: ~/TIG1/inbox/ has ECLRES_LGNINF.8xv and ECLRES_LGNBIT.8xv, and the screens did not show "archive payload offset mismatch" or "gate appvar not found".
Paste back: the screen text if it is not DONE.
Result:

## H010 [ ] Run the stories260K program LLAMAI on the physical calculator (added 2026-11-10, not blocking)
Why: the Stage 1 demo needs a device run. Every number so far is from the stand-in ROM in CEmu.
Files: ~/TIG1/calc/infer_llama_stories260k/bin_device/LLAMAI.8xp (build with ECLIPSE_DEVICE=1 first),
and the AppVars in ~/TIG1/build/P3-T05.4.3/LLW00.8xv to LLW04.8xv, LLTOK.8xv, and in ~/TIG1/build/P3-T05.4.4/
(LLTAB.8xv, LLFIN.8xv, LLFGO.8xv). LibLoad must be installed first (see H007).
Steps:
1. Install LibLoad on the calculator as in H007 (all 10 libraries archived).
2. Send the 5 LLW files, LLTOK, LLTAB, LLFIN, LLFGO and LLAMAI.8xp to the calculator with TI Connect CE.
3. Run LLAMAI from the PRGM menu. It prints text, then waits for a key.
4. Export the variable ECLRES as in H007, and drag it into ~/TIG1/inbox/.
Success looks like: ECLRES shows token_mism 0 and tokens_fnv1a32 3630512577.
Paste back: nothing else. If the screen showed an error message, paste the exact text under Result.
Result:

## DECISION NEEDED D001 [x] Gate G4 criterion "compiler beats the best fixed format" (added 2026-11-10, not blocking)
Why: the agent cannot pass G4 honestly. The only cycle-based objective (measured per-layer selection among plain C, zero-point C and MLT asm) ties the best fixed kernel on every network (experiments/E010_cost_based_kernel_selection/summary_measured_selection.md). The project's definition of done needs G4 PASSED.
Options (pick one, or write your own in DECISIONS.md):
1. Keep the criterion as written. G4 stays NOT PASSED; the project cannot reach v1.0 without a different objective.
2. Re-define the objective: for example weight bytes or peak RAM, where a per-layer choice among ternary LUT and INT8 kernels could differ from the best fixed format. The agent would need a new experiment for that.
3. Accept a tie as a pass for this project, with the limit stated in the report.
Steps: edit this item, change "[ ]" to "[x]", and write your choice in the Result line below.
Result: 2 (human, chat 2026-11-10). Re-define the G4 objective; see DECISIONS.md.

## H011 [ ] Run the Stage 2 forward program on the calculator (needed by P5-T01.5) (added 2026-11-10)
Why: confirms that the 32 greedy tokens from BOS are the same on the real calculator (the emulator is a stand-in ROM).
Files: ~/TIG1/calc/infer_stage2_forward/bin/S2FWD.8xp and the 54 AppVars in ~/TIG1/build/P5-T01.4/*.8xv
Steps:
1. Connect the calculator to the Mac with its USB cable. Open TI Connect CE.
2. Drag S2FWD.8xp and all .8xv files from build/P5-T01.4 onto the calculator in TI Connect CE. Choose "RAM" if asked.
   (The archive files may be sent as archived variables.)
3. On the calculator press [prgm], choose S2FWD, press [enter] twice. The run may take a long time (about 75 minutes of CPU time expected, so do not interrupt).
4. When the screen shows the program has finished, press any key.
5. In TI Connect CE, open Calculator Explorer, find the variable ECLRES, drag it into ~/TIG1/inbox/.
Success looks like: the file ~/TIG1/inbox/ECLRES.8xv exists.
Paste back: nothing, the file is enough.
Result:

Note (pass 23): the archive limit on the stand-in ROM is 42 sectors of 64 KB, each .8xv in one sector (E026). If the device refuses the mixed or all-ternary set, please report which file fails and the on-screen error (open question for H011).

## H012 [ ] Run the TI-Python INT8 dot product timing script on the physical calculator (needed by P5-T04) (added 2026-11-10)
Why: the Python coprocessor is not modelled by CEmu, so the coprocessor timing needs the real calculator (E012).
Files: ~/TIG1/calc/coprocessor_study/int8_dot_product_timing.py
Steps:
1. Connect the calculator to the Mac with its USB cable. Open TI Connect CE.
2. Drag the file above onto the calculator in TI Connect CE and choose "Python" or "Send to calculator" if asked. Do not update the OS.
3. On the calculator press [prgm], open the file, and choose Run from the Python menu (the key is not verified; use the on-screen menu).
4. Write down the three lines printed: "length 256 dot -145152", "median_ms ...", and "min_ms ... max_ms ...".
5. If the screen shows RuntimeError about ticks_ms, copy the exact message.
Success looks like: the dot line reads -145152 and a median_ms value is printed.
Paste back: the printed lines under Result.
Result:

## H011 note (2026-11-12, Stage 3)
The old Stage 2 device speed run is cut by the Stage 3 plan; P5-T01 and P5-T01.5 are abandoned. No action is needed for Stage 2. Stage 3 device validation will be queued under H014 after the bundle is ready.

## H012 note (2026-11-12, Stage 3)
The TI-Python coprocessor timing task is cut by the Stage 3 plan as out of scope; P5-T04 is abandoned. No action is needed.

## H006 note (2026-11-12, Stage 3)
Claude Code sign-in is only required by the old Claude Code driver. The Stage 3 Codex data lane uses the Codex CLI account instead.

## H013 [x] Review provisional Stage 3 gold chat set (added 2026-11-12)
Why: the gold set defines the exact behavior copied by bulk generation; owner review can remove or correct weak examples.
Files: `~/TIG1/datasets/stage3_chat/gold/accepted_global.jsonl` and `~/TIG1/datasets/stage3_chat/gold/README.txt`.
Steps:
1. Open `accepted_global.jsonl` as text and review each conversation for factual errors, wrong `<calc>` results, style problems, or replies that exceed the target length.
2. In `README.txt`, list the conversation IDs to delete or fix, with a short reason for each. Do not edit raw generated shards.
3. Refer to each record by its 1-based line number. Mark `[x]` below and write `review complete` under Result when finished. The dataset remains provisional until reviewed.
Success looks like: the review file has any IDs to remove/fix, or says `none`; gold generation can proceed without waiting for review.
Result:
Result: review complete


## H014 [ ] Run ECLCHAT device bundle on the physical calculator (added 2026-11-18)
Why: verifies end-to-end Stage 3 chatbot inference on the real TI-84 Plus CE hardware.
Files: `build/ECLCHAT_UPLOAD/` (19 transfer files). See `UPLOAD_INSTRUCTIONS.txt` in the bundle.
Steps:
1. Connect the calculator with USB. Open TI Connect CE or TiLP.
2. Transfer all 18 `.8xv` AppVars to **Archive** memory (Flash ROM), including both split-program AppVars.
3. Transfer `ECLCHAT.8xp` to calculator memory (RAM or Archive).
4. Launch arTIfiCE (or press `[prgm]`), run `ECLCHAT`.
5. Verify the chatbot banner "ECLIPSE CHAT", autocomplete bar on F1-F5 softkeys, and ask a question (e.g. math problem `(100-20)/5` or casual greeting).
6. Film/photograph the screen and export the `ECLRES` AppVar (if generated) into `~/TIG1/inbox/`.
Success looks like: chatbot responds on device screen and completes inference.
Result:



## Updates from the human (2026-11-17)

H001 result (calculator facts): OS 5.8.2.0029. Edition: Python (body reads TI-84 Plus CE PYTHON). About screen: PROD # 13-07-05-1D00, ID 13012-1A05B. Memory screen: RAM FREE 152891, ARC FREE 3014K. Inequalz is installed. Serial on the back reads G144030C6; the last character is a digit, so the revision letter is not confirmed. Item stays open only for the revision letter.

H002 result (jailbreak): done with arTIfiCE v2.1 (the release listing OS 5.8.2), not v3. The project file is third_party/artifice_v2.1/arTIfiCE_v2.1.8xp (sha256 46e2cd27...). It runs from the prgm menu as program A and shows "arTIfiCE SHELL 2.1 / No ASM programs found!". OS was not updated. Do not update to 5.8.3 or later.

H003 result (emulator): the real ROM is at eclipse_private/calculator.rom (4,194,304 bytes, sha256 381659b5...), dumped from the 5.8.2 calculator with CEmu's wizard. It contains the string 5.8.2.0029 and Python. The old OS 5.3 stand-in is now eclipse_private/old_roms/standin_os53_NOT_IN_USE.rom (sha256 ef2ef036...) and is not used. Headless state with arTIfiCE installed: eclipse_private/cemu_state_headless_artifice.ce (made by tools/headless_make_artifice_state.sh). The state saved in CEmu GUI (cemu_state_jailbroken.ce) does not load in the headless build: image version 0xCECE0017 vs 0xCECE001C.

H015 result (ECLIPSE launcher on the real calculator, new item): ECLIPSE device build (ECLIPSE_DEVICE=1) sent to RAM with all 10 LibLoad libraries archived. Run from the arTIfiCE shell, chose entry 2. ECLRES exported to inbox/ECLRES.8xv. Decoded: run_status COMPLETE, menu_entries 4, chosen_entry 2. Matches the emulator test on the 5.8.2 ROM.
