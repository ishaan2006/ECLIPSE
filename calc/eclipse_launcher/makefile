
# ----------------------------
# ECLIPSE: P5-T03 launcher menu (shows the four ECLIPSE entries and records the chosen one)
# ----------------------------

NAME = ECLIPSE
DESCRIPTION = "ECLIPSE LAUNCHER"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
