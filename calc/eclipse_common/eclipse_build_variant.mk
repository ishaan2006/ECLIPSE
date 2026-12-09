# Shared build switch for ECLIPSE calculator programs (included by each program makefile after CFLAGS).
#   make            (default, emulator build): result block stays in RAM, no LibLoad libraries linked.
#   make ECLIPSE_DEVICE=1 (device build): ECLRES AppVar is saved, LibLoad libraries are linked,
#                   output goes to bin_device/ and obj_device/ so emulator builds are not overwritten.
ECLIPSE_DEVICE ?= 0
ifeq ($(ECLIPSE_DEVICE),1)
CFLAGS += -DECLIPSE_SAVE_RESULT_APPVAR
BINDIR = bin_device
OBJDIR = obj_device
else
LIBLOAD_LIBS =
endif
