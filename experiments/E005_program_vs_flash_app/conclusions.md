# E005 conclusions

No measurement. The emulator refused to install the flash App (`BENCHAPP.8ek`) on the stand-in ROM with
`D-USB error 0x002C (invalid certificate)`. So the program-vs-App comparison could not be made.

Predictions in hypothesis.md are NOT tested. They are not reported as confirmed or falsified.

Device half: abandoned. Installing an App on the physical calculator needs an installer, and no installer is
used under ECLIPSE_AGENT.md section 2. The human's device is OS 5.8.5 (Python edition), where the arTIfiCE route
would be the only option and it needs the human's own action (H002, already answered).

What was reused instead: the flash-vs-RAM weight question that matters for the design is already measured
in E004 (archived weights cost +0.85 % per layer, identical to the E003 per-access penalty). P3-T02 is closed on that
basis.

Build command, if an App path is ever needed (not used):
    make -C calc/bench_layer_weight_regions APPLICATION=YES   (needs an APPLICATION=YES branch in the makefile)
