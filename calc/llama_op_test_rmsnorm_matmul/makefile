# ----------------------------
# LLOPT: P3-T05.4.1 rmsnorm and int8 matmul of stories260K
# ----------------------------

NAME = LLOPT
DESCRIPTION = "ECLIPSE LLAMA OPS"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
