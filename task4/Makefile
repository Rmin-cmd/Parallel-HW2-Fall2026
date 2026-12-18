CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm

export OMP_DYNAMIC = FALSE
export OMP_PROC_BIND = close
export OMP_PLACES = cores

.PHONY: all test sweep diagnostic plots clean distclean

all: heat

heat: heat.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: heat
	python3 scripts/test_4.py

sweep: test
	python3 scripts/sweep_4.py

diagnostic: test
	python3 scripts/sweep_4.py --diagnostic-only

plots:
	python3 scripts/plot_4.py

clean:
	rm -f heat

distclean: clean
	rm -f results/correctness/task4.csv \
	      results/convergence/raw.csv \
	      results/convergence/summary.csv \
	      results/diagnostic/residual_history.csv \
	      results/environment.txt
	rm -f plots/*.png plots/*.csv
