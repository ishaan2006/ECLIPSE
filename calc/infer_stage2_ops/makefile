# ----------------------------
# S2OPS: P5-T01.3.3 Stage 2 rmsnorm, rope, softmax and silu against the host integer reference
# ----------------------------

NAME = S2OPS
DESCRIPTION = "ECLIPSE STAGE2 OPS"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
