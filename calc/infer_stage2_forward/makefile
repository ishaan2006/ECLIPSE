# ----------------------------
# S2FWD: P5-T01.4.2 Stage 2 forward pass at position 0 (BOS) against the host integer reference
# ----------------------------

NAME = S2FWD
DESCRIPTION = "ECLIPSE STAGE2 FWD"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
