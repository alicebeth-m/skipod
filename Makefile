CXX ?= c++
MPICXX ?= mpicxx
NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
CXXFLAGS ?= -std=c++11 -O2 -Wall -Wextra
NVCCFLAGS ?= -std=c++11 -O2
ifeq ($(PROFILE),1)
PROFILE_FLAGS := -DPROFILE_RUN
endif

ifeq ($(shell uname -s),Darwin)
LIBOMP_PREFIX ?= $(shell brew --prefix libomp)
OPENMP_FLAGS ?= -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include -L$(LIBOMP_PREFIX)/lib -lomp
else
OPENMP_FLAGS ?= -fopenmp
endif

all: cpu mpi_cuda

cpu: serial serial_omp mpi mpi_omp

serial: src/serial.cpp src/profile.hpp
	$(CXX) $(CPPFLAGS) $(PROFILE_FLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

serial_omp: src/serial.cpp src/profile.hpp
	$(CXX) $(CPPFLAGS) $(PROFILE_FLAGS) -DUSE_OPENMP $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(OPENMP_FLAGS) $(LDLIBS)

mpi: src/main.cpp src/profile.hpp
	$(MPICXX) $(CPPFLAGS) $(PROFILE_FLAGS) -DOMPI_SKIP_MPICXX $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

mpi_omp: src/main.cpp src/profile.hpp
	$(MPICXX) $(CPPFLAGS) $(PROFILE_FLAGS) -DOMPI_SKIP_MPICXX -DUSE_OPENMP $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(OPENMP_FLAGS) $(LDLIBS)

mpi_cuda: src/mpi_cuda.cu src/profile.hpp
	$(NVCC) -arch=$(ARCH) -ccbin "$(HOST_COMP)" $(CPPFLAGS) $(PROFILE_FLAGS) -DOMPI_SKIP_MPICXX $(NVCCFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS) -lstdc++ -lm

clean:
	rm -f serial serial_omp mpi mpi_omp mpi_cuda

.PHONY: all cpu clean
