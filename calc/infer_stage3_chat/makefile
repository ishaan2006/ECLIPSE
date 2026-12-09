NAME = ECLCHAT
DESCRIPTION = "ECLIPSE STAGE3 CHATBOT"
COMPRESSED = YES
COMPRESSED_MODE = zx0
ARCHIVED = YES
EXTRA_C_SOURCES = ../eclipse_common/eclipse_archive_payload.c
# snprintf is renamed so the 6 KB libc printf is never called and the linker drops it (stage3_mini_printf.c).
CFLAGS = -Wall -Wextra -Oz -Dsnprintf=eclipse_mini_snprintf -Dvsnprintf=eclipse_mini_vsnprintf
CXXFLAGS = -Wall -Wextra -Oz
include ../eclipse_common/eclipse_build_variant.mk
include $(shell cedev-config --makefile)

# Keep code below the LCD framebuffer without changing model-kernel inlining.
$(OBJDIR)/src/stage3_calc_eval.c.bc $(OBJDIR)/src/main.c.bc $(OBJDIR)/src/stage3_cas.c.bc: CFLAGS += -fno-inline-functions
