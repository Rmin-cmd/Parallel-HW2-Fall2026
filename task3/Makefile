CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm
export OMP_DYNAMIC = FALSE
export OMP_PROC_BIND = close
export OMP_PLACES = cores
.PHONY: all test sweep profile plots test-3a test-3b sweep-3a sweep-3b profile-3a plots-3a plots-3b clean
all: heat
heat: heat.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
test: heat
	python3 scripts/run.py test all
test-3a test-3b: heat
	python3 scripts/run.py test $(@:test-%=%)
sweep: sweep-3a sweep-3b
sweep-3a: test-3a
	python3 scripts/run.py sweep 3a
sweep-3b: test-3b
	python3 scripts/run.py sweep 3b
profile: profile-3a
profile-3a: test-3a
	python3 scripts/run.py profile 3a
plots: plots-3a plots-3b
plots-3a plots-3b:
	python3 scripts/run.py plots $(@:plots-%=%)
clean:
	rm -f heat
