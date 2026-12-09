# ----------------------------
# BENCHLAY: E004 one dense int8 layer, weights in RAM, VRAM or archive (P3-T01)
# ----------------------------

NAME = BENCHLAY
ICON = icon.png
DESCRIPTION = "ECLIPSE layer weight regions"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
