# ----------------------------
# ECLIPSE result block self-test (P1-T01 / P1-T02)
# ----------------------------

NAME = ERSTEST
ICON = icon.png
DESCRIPTION = "ECLIPSE result block self test"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c
# No LibLoad libraries: the emulator test reads the RAM result block only (ECLIPSE_SAVE_RESULT_APPVAR is off).

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
