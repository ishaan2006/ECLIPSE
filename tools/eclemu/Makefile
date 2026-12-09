# eclemu: headless ECLIPSE test harness on the CEmu core.
# Build: make CEMU=/path/to/CEmu   (CEmu checkout with cpu_inst_hook.patch applied)
CEMU ?= ../CEmu
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=gnu11
CPPFLAGS += -I$(CEMU)/core

all: eclemu

$(CEMU)/core/libcemucore.a:
	$(MAKE) -C $(CEMU)/core CC=$(CC) CFLAGS="-O3 -std=gnu11 -fPIC -w" lib

eclemu: eclemu.c $(CEMU)/core/libcemucore.a
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ eclemu.c $(CEMU)/core/libcemucore.a -lm -lpthread

clean:
	rm -f eclemu
.PHONY: all clean
