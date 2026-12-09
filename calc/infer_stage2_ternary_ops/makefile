# ----------------------------
# S2LUTOP: P5-T01.3.2 Stage 2 ternary LUT dense layer (layer0.w1) against the host integer reference
# ----------------------------

NAME = S2LUTOP
DESCRIPTION = "ECLIPSE STAGE2 TERNARY LUT"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CFLAGS += $(SHAPE_DEFINES)
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
