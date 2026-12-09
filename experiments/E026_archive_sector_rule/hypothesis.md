# E026 hypothesis: how CEmu's TI-OS places archived AppVars (committed before the run)

Question: E025 refused archive loads at 2.08 MB (name order) and 1.56 MB (ascending order), while E001 reports
2,751,866 free archive bytes. Is the refusal caused by one AppVar having to fit inside one 64 KB flash sector?

Model under test (sector rule, next-fit): the archive has 42 usable 64 KB sectors. An AppVar (payload + header of
0 to 59 bytes) must lie entirely inside one sector. Files are placed in order into the current sector; when the next
file does not fit, the tail of the sector is wasted and placement moves to the next sector. 42 x 65,536 = 2,752,512,
which matches E001's free-space figure. E025 is reproduced by this model for overhead 0 to 59 bytes (analysis.py),
and first-fit placement is not reproduced.

Total-size rule (the alternative): any file fits while the cumulative total is below the free space (2,751,866).

Predictions (send-file archive, one 1 s slice after each send, fresh emulator session per series):

- Series A: 50 files of 33,872 payload bytes, named E26A000..E26A049.
  Sector rule: one file per sector (2 x 33,872 > 65,536), so exactly 42 accepted and the 43rd refused.
  Total rule: 81 accepted (2,751,866 / 33,872 = 81.2).
- Series B: 140 files of 16,976 payload bytes, named E26B000..E26B139.
  Sector rule: three per sector (3 x 16,976 = 50,928; 4 x 16,976 = 67,904 > 65,536), so 126 accepted and the 127th refused.
  Total rule: 162 accepted, so all 140 accepted.

Falsified if: series A accepts 60 or more files, or series B accepts all 140 files, or a refusal happens at a
different count than 42 (A) or 126 (B) by more than one file.

Labels: CEmu-standin-rom. Measurement is send-only; no program is run.
