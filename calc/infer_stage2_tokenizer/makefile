# ----------------------------
# S2TOK: P5-T02.2 Stage 2 integer BPE encoder against 20 golden prompts (SentencePiece oracle)
# ----------------------------

NAME = S2TOK
DESCRIPTION = "ECLIPSE STAGE2 TOK"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
