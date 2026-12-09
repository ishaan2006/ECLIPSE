# ----------------------------
# ZPMLT: P6-T02.3 INT8 zero-point MLT dense layer, 256 -> 640 (same codes and activations as S2LUTOP)
# ----------------------------

NAME = ZPMLT
DESCRIPTION = "ECLIPSE ZERO POINT MLT"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c
EXTRA_ASM_SOURCES = ../infer_mnist_int8_mlp/asm/dot_row_mlt.s

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
