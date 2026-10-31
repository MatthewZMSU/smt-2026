CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp

.PHONY: all test test-sequential

all: sequential openmp

sequential: sequential_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

openmp: openmp_solver.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) $(LDFLAGS) $< $(LDLIBS) -o $@

test: test-sequential

test-sequential: sequential
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
