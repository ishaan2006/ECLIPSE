# ----------------------------
# COMPMLP: P4-T01 generic runner for a model compiled by compiler/eclipse_compile.py
# ----------------------------

# The generated header (eclipse_model_layers.h) is read from this folder. Build it first with compiler/eclipse_compile.py.
ECLIPSE_MODEL_BUILD_DIR ?= ../../build/P4-T01/mnist_int8_mlp

NAME = COMPMLP
DESCRIPTION = "ECLIPSE compiled model"
COMPRESSED = NO
ARCHIVED = NO

EXTRA_C_SOURCES = ../eclipse_common/eclipse_result_block.c ../eclipse_common/eclipse_archive_payload.c ../eclipse_common/eclipse_benchmark_protocol.c

CFLAGS = -Wall -Wextra -Oz -I$(ECLIPSE_MODEL_BUILD_DIR)
CXXFLAGS = -Wall -Wextra -Oz

# ----------------------------

include ../eclipse_common/eclipse_build_variant.mk

include $(shell cedev-config --makefile)
