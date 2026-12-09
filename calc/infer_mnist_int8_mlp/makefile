# ----------------------------
# MLPINF: P2-T04 INT8 MNIST MLP on the calculator
# ----------------------------

# MLP_VARIANT selects one rung of the E006 ladder:
#   plain (rung 1, MLPINF), zero_point (rung 2, MLPZINF, weights uint8 = int8 + 128 in AppVar MLPZ),
#   mlt (rung 3, MLPMINF, zero-point weights and the MLT assembly dot product in asm/dot_row_mlt.s).
MLP_VARIANT ?= plain
ifeq ($(MLP_VARIANT),zero_point)
NAME = MLPZINF
OBJDIR = obj_zero_point
else ifeq ($(MLP_VARIANT),mlt)
NAME = MLPMINF
OBJDIR = obj_mlt
EXTRA_ASM_SOURCES = asm/dot_row_mlt.s
else
NAME = MLPINF
endif
DESCRIPTION = "ECLIPSE INT8 MLP"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
ifneq ($(filter zero_point mlt,$(MLP_VARIANT)),)
CFLAGS += -DMLP_ZERO_POINT_WEIGHTS
endif
ifeq ($(MLP_VARIANT),mlt)
CFLAGS += -DMLP_MLT_KERNEL
endif
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
