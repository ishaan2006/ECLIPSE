# ----------------------------
# BENCHMEM: E003 memory access costs (P1-T04.2)
# ----------------------------

NAME = BENCHMEM
ICON = icon.png
DESCRIPTION = "ECLIPSE memory access costs"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
