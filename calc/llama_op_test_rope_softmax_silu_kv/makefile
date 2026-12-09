# ----------------------------
# LLOP2: P3-T05.4.2 rope, softmax, silu and kv store of stories260K
# ----------------------------

NAME = LLOP2
DESCRIPTION = "ECLIPSE LLAMA OPS 2"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
