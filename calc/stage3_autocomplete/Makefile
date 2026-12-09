# ----------------------------
# S3AUTO: S3-T13 Stage 3 dictionary autocomplete and next-word softkey lookup against 100 golden cases
# ----------------------------

NAME = S3AUTO
DESCRIPTION = "ECLIPSE STAGE3 AUTO"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
