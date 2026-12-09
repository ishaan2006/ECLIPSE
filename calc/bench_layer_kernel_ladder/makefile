# ----------------------------
# LAYPLAIN / LAYZERO / LAYMLT: P4-T10.2 per-layer INT8 kernel ladder (E010 measured table)
# ----------------------------

# LAYER_VARIANT selects one kernel: plain (LAYPLAIN, weights LKW), zero_point (LAYZERO, weights LKZ),
# mlt (LAYMLT, weights LKZ and the MLT assembly from calc/infer_mnist_int8_mlp/asm, reused, not copied).
LAYER_VARIANT ?= plain

# The generated header (layer_shape_table.h) is read from this folder. Build it first with
# experiments/E010_cost_based_kernel_selection/source/make_layer_shapes_appvars.py.
LAYER_SHAPE_BUILD_DIR ?= ../../build/P4-T10

ifeq ($(LAYER_VARIANT),zero_point)
NAME = LAYZERO
OBJDIR = obj_zero_point
else ifeq ($(LAYER_VARIANT),mlt)
NAME = LAYMLT
OBJDIR = obj_mlt
EXTRA_ASM_SOURCES = ../infer_mnist_int8_mlp/asm/dot_row_mlt.s
else
NAME = LAYPLAIN
OBJDIR = obj_plain
endif
DESCRIPTION = "ECLIPSE layer kernel"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz -I$(LAYER_SHAPE_BUILD_DIR)
ifneq ($(filter zero_point mlt,$(LAYER_VARIANT)),)
CFLAGS += -DLAYERK_ZERO_POINT_WEIGHTS
endif
ifeq ($(LAYER_VARIANT),mlt)
CFLAGS += -DLAYERK_MLT
endif
ifeq ($(LAYER_NEGATIVE_CONTROL),1)
CFLAGS += -DLAYERK_NEGATIVE_CONTROL
endif
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
