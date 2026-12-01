# Warning flags shared by Makefile.config.920f and Makefile.config.simulator.
# Keep identical to cluster production — do not add -DNDEBUG or -DOMPI_SKIP_MPICXX here.
WARN_CPPFLAGS += -Wall -Wextra -Wpedantic
WARN_CPPFLAGS += -Werror -Wno-array-bounds
WARN_CPPFLAGS += -Wno-c99-extensions
