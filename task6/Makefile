CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm

export OMP_DYNAMIC = FALSE
export OMP_PROC_BIND = close
export OMP_PLACES = cores

.PHONY: all test sweep profile instrument plots bonus bonus-plots clean distclean

all: heat

heat: heat.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: heat
	python3 scripts/test_6.py

sweep: test
	python3 scripts/sweep_6.py

profile: heat
	python3 scripts/profile_6.py

instrument: heat
	python3 scripts/instrument_sections.py

plots:
	python3 scripts/plot_6.py

# Optional Task 6 bonus: compare the required three-pass data-parallel
# diagnostics against the fused one-pass data-parallel diagnostics.
bonus: test
	python3 scripts/bonus_6.py

bonus-plots:
	python3 scripts/plot_bonus_6.py

clean:
	rm -f heat

# Raw evidence is preserved by clean. Use distclean only deliberately.
distclean: clean
	rm -f results/correctness/task6.csv
	rm -f results/functional/functional.csv results/functional/summary.csv
	rm -f results/instrumentation/sections.csv
	rm -f results/profiling/*.txt results/inputs/*.bin results/environment.txt
	rm -f results/bonus/fused.csv results/bonus/fused_summary.csv
	rm -f plots/*.png perf/*.txt
