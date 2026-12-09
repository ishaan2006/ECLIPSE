# ----------------------------
# I8ROWS: P4-T11.2.1 INT8 layer with one Q24 scale per row, 256 -> 640 (same layer as S2LUTOP)
# ----------------------------

NAME = I8ROWS
DESCRIPTION = "ECLIPSE INT8 ROW SCALE"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c
EXTRA_ASM_SOURCES = ../infer_mnist_int8_mlp/asm/dot_row_mlt.s

CFLAGS = -Wall -Wextra -Oz
CFLAGS += $(SHAPE_DEFINES)
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
