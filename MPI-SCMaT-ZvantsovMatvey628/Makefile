CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
MPICXX ?= mpicxx

.PHONY: all test test-sequential test-mpi

all: sequential openmp

sequential: sequential_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

openmp: openmp_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

mpi: mpi_solver.cpp
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

test: test-sequential

test-sequential: sequential
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

test-mpi: mpi
	PYTHONDONTWRITEBYTECODE=1 python3 tests/check_mpi.py
