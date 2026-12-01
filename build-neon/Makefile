NODE_CPU ?= $(shell g++ -mcpu=native -Q --help=target | awk '$$1=="-mcpu="{print $$2}')
NODE_TUNE = $(firstword $(subst +, ,$(NODE_CPU)))
CXX = mpicxx
CPPFLAGS = $(shell pkg-config --cflags jsoncpp 2>/dev/null) -Isrc/include -Ideps/install/include -I/usr/include/openblas -I/usr/include/lapacke -DOMPI_SKIP_MPICXX -DUSE_OPENMP -DUSE_CBLAS -DUSE_LAPACK -DUSE_SCALAPACK -DUSE_FFTW -DUSE_HYPRE -DUSE_SSTRUCTMG -DUSE_MG_3d7 -DLOW_MEMORY -DFP16_FLAG -DENABLE_TIMER
CXXFLAGS = -std=gnu++17 -O3 -mcpu=$(NODE_CPU)+nosve -mtune=$(NODE_TUNE) -ffp-contract=fast -fno-math-errno -fopt-info-vec-optimized=$@.vec -fopenmp -MMD -MP
include upstream/src/objects.mk
objects := $(addprefix obj/,$(filter-out stencil_sve.o stencil_sme.o linalg_sve.o,$(OBJSC)))
objects += obj/sdc_witness.o
all: xlsdft
obj/%.o: src/%.cpp Makefile
	@mkdir -p obj
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
recheck_objects = $(filter-out obj/chefsi_double.o,$(objects)) obj/chefsi_double-recheck.o
obj/chefsi_double-recheck.o: src/chefsi_double.cpp Makefile
	@mkdir -p obj
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DXLSDFT_SDC_BAND_RECHECK -c $< -o $@
xlsdft: link_objects = $(objects)
xlsdft-recheck: link_objects = $(recheck_objects)
xlsdft: $(objects)
xlsdft-recheck: $(recheck_objects)
xlsdft xlsdft-recheck: deps/install/lib64/libHYPRE.a deps/install/lib/libopenblas-nosve.a deps/scalapack/build/lib/libscalapack.a
	$(CXX) -fopenmp -o $@ $(link_objects) deps/install/lib64/libHYPRE.a deps/scalapack/build/lib/libscalapack.a -llapacke -llapack deps/install/lib/libopenblas-nosve.a -lfftw3 -lfftw3f -ljsoncpp -lgfortran -lm -ldl -lcrypto
-include $(objects:.o=.d) obj/chefsi_double-recheck.d
