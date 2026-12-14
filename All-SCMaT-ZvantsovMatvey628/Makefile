CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
MPICXX ?= mpicxx
NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11

.PHONY: all test test-sequential test-mpi

all: sequential openmp

sequential: sequential_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

openmp: openmp_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

mpi: mpi_solver.cpp
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

mpi_openmp: mpi_openmp_solver.cpp
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

mpi_cuda: mpi_cuda_solver.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $(LDFLAGS) $< $(LDLIBS) -lstdc++ -lm -o $@

test: test-sequential

test-sequential: sequential
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

test-mpi: mpi
	PYTHONDONTWRITEBYTECODE=1 python3 tests/check_mpi.py
