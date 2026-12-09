# ----------------------------
# S2MIX: P4-T11.4.3 Stage 2 forward pass with 31 INT8 row-scale matrices and the ternary LUT for the rest.
# Build for 8 steps (emulator check): make MIX_STEPS=8 (program S2MX8). Default: 32 steps (program S2MIX).
# ----------------------------

ifdef MIX_STEPS
NAME = S2MX8
CFLAGS_STEPS = -DGENERATION_STEPS=$(MIX_STEPS)
else
NAME = S2MIX
CFLAGS_STEPS =
endif
DESCRIPTION = "ECLIPSE STAGE2 MIX"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c
EXTRA_ASM_SOURCES = ../infer_mnist_int8_mlp/asm/dot_row_mlt.s

CFLAGS = -Wall -Wextra -Oz $(CFLAGS_STEPS)
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
