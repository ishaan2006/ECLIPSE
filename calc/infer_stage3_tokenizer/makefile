# ----------------------------
# S3TOK: S3-T07 Stage 3 tok_v1 integer BPE encoder + decoder against 20 golden prompts
# ----------------------------

NAME = S3TOK
DESCRIPTION = "ECLIPSE STAGE3 TOK"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
