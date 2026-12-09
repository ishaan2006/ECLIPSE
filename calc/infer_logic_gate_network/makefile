# ----------------------------
# LGNINF: P2-T06 logic gate network interpreter
# ----------------------------

LGN_VARIANT ?= byte
ifeq ($(LGN_VARIANT),bitsliced)
NAME = LGNBIT
OBJDIR = obj_bitsliced
else
NAME = LGNINF
endif
DESCRIPTION = "ECLIPSE gate network"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_benchmark_protocol.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
ifeq ($(LGN_VARIANT),bitsliced)
CFLAGS += -DLGN_BITSLICED
endif
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
