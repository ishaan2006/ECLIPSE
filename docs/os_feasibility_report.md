# OS feasibility report: can ECLIPSE run as a standalone OS on a TI-84 Plus CE Python edition?

Task: P5-T05 (writing only, no device or emulator measurement). Status of claims:
`[primary]` = TI or arTIfiCE project page, `[forum]` = community report (Cemetech), `[UNVERIFIED]` = not checked.
No claim in this report is a measured ECLIPSE result. E013 (what an OS-coexistent runtime can control) is
not run; see section 4.

## 1. Conclusion

A standalone ECLIPSE OS cannot be installed on the Python edition used by the project. Every route to
native code on the calculator runs inside the stock TI operating system, and ECLIPSE must run as a program
on top of it. The stand-in ROM used for emulation (OS 5.3, not a Python edition) does not change this,
because the target device is the Python edition.

## 2. Why a standalone OS is blocked

- **Signed OS.** Community reports say the boot code checks the OS image on every reset: a SHA-256 checksum
  of the OS, compared against a 2048-bit RSA signature whose key lives in the boot code. `[forum]`
  (Cemetech posts linked from the web search of 2026-11-10; the exact forum threads are listed in section 6.)
  The manual's own platform table (section 7) gives the same conclusion as a `HIGH` confidence fact.
- **Boot code.** Forum sources say revision M and later hardware (every Python edition) blocks custom OS
  flashing through its boot code, and that boot code taken from a revision M unit does not work on earlier
  hardware. `[forum]`
- **Boot-code hacks exist for pre-revision-M hardware only**, as far as the sources found show. A boot hack
  for the 83PCE was reported to work on all pre-revision-M hardware. No comparable hack for revision M was
  found. `[forum]`
- **"Unpatchable" is an overstatement.** The sources describe revision M as hard to modify, not provably
  unpatchable. This report therefore says "blocked with the known methods", not "impossible". `[forum]`
- **Python co-processor.** A Cemetech poster states the Python co-processor is physically absent on
  non-Python editions, so a Python interpreter cannot be added to a non-Python unit by software. `[forum]`
  This matters for P5-T04 (the coprocessor study), which needs the Python edition.

## 3. What is possible without a custom OS

- **Native programs through a jailbreak.** arTIfiCE (`[primary]`, project page yvantt.github.io/arTIfiCE)
  lists TI-84 Plus CE (Python) among supported models for OS 5.5 to 5.8. Its project page is the source
  for the supported-model list; it does not say how long a given version keeps working.
- **The jailbreak is version-bound.** Forum reports say TI patched the bug arTIfiCE used in OS 5.8.3, and
  that a later arTIfiCE v2.0 release targets OS 5.8.3 and 5.6.5. Whether v2.0 works on the current Python OS
  (5.8.5, the target device here) is `[UNVERIFIED]`. The project's own platform table records arTIfiCE v3
  for OS 5.8.5 `[UNVERIFIED: v3 is named in the project manual, not checked against the project page]`.
- **Stand-in emulation.** The emulator work uses a non-Python stand-in ROM (OS 5.3), where native code runs
  without a jailbreak. Results from it are labelled `CEmu-standin-rom` and do not transfer to the Python
  edition without a device run.
- **Apps.** An unsigned App build (E005) was rejected by the stand-in ROM with a certificate error
  (`D-USB error 0x002C`), so the App path needs the same jailbreak. E005 is abandoned for this reason.

## 4. What an OS-coexistent runtime can control (E013 not run)

Only the parts that ECLIPSE already measured or can use by normal programs are listed. Nothing here is a
measured E013 result.

- LCD and text output through the toolchain routines (used by the result block and the LLAMAI screen).
- Keypad input through the toolchain's key routines (used for the launch key sequences in the runner).
- Archived AppVars read in place (weights and tables, used by S2FWD and S2TOK).
- Hardware timers 1 and 2 (Timer 2 was used by the benchmarks; Timer 3 belongs to TI-OS USB and is not touched).
- Not covered by any ECLIPSE measurement: USB, the Python co-processor, and the flash cache behaviour
  beyond the manual's model.

## 5. What remains blocked

- A custom OS on any Python edition (signed OS, boot code). Blocked with the known methods.
- The Python co-processor for ECLIPSE: available only through TI-Python, not from native code. P5-T04 is a
  human device study for this reason.
- Native code on the target device after OS 5.8.3: depends on a jailbreak whose compatibility with 5.8.5 is
  not verified. Human action (H002 in the queue) would be needed; the agent does not install jailbreaks on
  the physical calculator.
- Product status: a Wikipedia entry says TI discontinued the TI-84 CE Python in 2026 and moved Python to the
  TI-84 Evo `[UNVERIFIED: not confirmed from a primary TI source]`. If this is true, Python editions may stop
  receiving OS updates. This does not change the conclusion above.

## 6. Sources

- arTIfiCE project page: https://yvantt.github.io/arTIfiCE/ (`[primary]`)
- arTIfiCE v2.0 release note (Cemetech): https://www.cemetech.net/news/2025/8/1051/_/artifice-v20-released-ti-84-plus-ce-jailbreak-for-583-and-565 (`[forum]`)
- Cemetech arTIfiCE 2020 news: https://cemetech.net/news/2020/9/959/_/artifice-restores-ti-84-plus-ce-native-code-for-now (`[forum]`)
- TI education site, CE-T Python OS listing: https://education.ti.com/eu/software/details/en/D278A0ACF2D448BC8FC2D94EF50DD8FD/TI-84_Plus_CE-T_Python_OS (`[primary]` for the listing; version claim only)
- Wikipedia, TI-84 Plus CE series: https://en.wikipedia.org/wiki/TI-84_Plus_CE_series (`[UNVERIFIED]` for the 2026 discontinuation claim)
- Cemetech forum threads on boot code and revision M (listed by the search, read as summaries only, `[forum]`): https://www.cemetech.net/forum/viewtopic.php?p=286397 , https://www.cemetech.net/forum/viewtopic.php?p=287733

## 7. Limits of this report

- Sources are mostly forum posts. None was read in full; claims come from search summaries.
- No calculator or emulator measurement was made for this report.
