# ----------------------------
# NOPBNCH: nop_loop_1000 timing benchmark (P1-T03)
# ----------------------------

NAME = NOPBNCH
ICON = icon.png
DESCRIPTION = "ECLIPSE nop loop benchmark"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
