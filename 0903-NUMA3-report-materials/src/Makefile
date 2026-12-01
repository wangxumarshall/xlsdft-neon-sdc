# Override OpenMP/SME kernel team size: make NT=36  (default from Makefile.config)
NT ?= 36

# Optional LVTX backend objects (set in Makefile.config.920f when USE_LVTX_BACKEND=1).
BACKEND_OBJSC ?=

include Makefile.config

# Required by xlsdft_backend.h (do not rely on Makefile.config copy alone on cluster).
CPPFLAGS += -DXLSDFT_BACKEND_FREE
ifeq ($(BACKEND_OBJSC),)
BACKEND_OBJSC := backend_free.o lvtx_backend.o
endif

include objects.mk

# make 会自动选择 Makefile 文件中出现的第一个目标。
all: a.out

.PHONY: objs
objs: $(OBJSC)

ifeq ($(USE_LVTX_BACKEND), 1)
.PHONY: pin-check
pin-check: check_lvtx_blas_pin.py
	@LVTX_BLAS_ROOT="$(LVTX_BLAS_ROOT)" python3 ./check_lvtx_blas_pin.py

LVTX_INCLUDES := -Iinclude/lvtx_dsygvd_local -I$(LVTX_BLAS_ROOT)

backend_free.o: backend_free.cpp pin-check
	$(CC) -c $(CFLAGS) $(CPPFLAGS) $(LVTX_INCLUDES) $< -o $@

lvtx_backend.o: lvtx_backend.cpp pin-check
	$(CC) -c $(CFLAGS) $(CPPFLAGS) $(LVTX_INCLUDES) $< -o $@
endif

%.o : %.cpp
	$(CC) -c $(CFLAGS) $(CPPFLAGS) $< -o $@

a.out: $(OBJSC)
	$(CC) -o $(BINBASE) $^ $(CFLAGS) $(LDFLAGS) $(LDLIBS)

.PHONY: clean
clean:
	rm -f $(OBJSC) $(BINBASE) main.o
