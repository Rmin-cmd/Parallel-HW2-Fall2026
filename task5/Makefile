CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm

export OMP_DYNAMIC = FALSE
export OMP_PROC_BIND = close
export OMP_PLACES = cores

.PHONY: all test scaling break-even adaptive sweep profile plots clean distclean

all: heat

heat: heat.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: heat
	python3 scripts/test_5.py

scaling: test
	python3 scripts/sweep_5a.py

break-even: test
	python3 scripts/break_even_5b.py

adaptive: test
	python3 scripts/adaptive_5c.py

# Scientifically safer: stops after training sweep so you can inspect and freeze threshold.
sweep: scaling break-even
	@echo "Task 5a + 5b complete. Inspect results/break_even/summary.csv, then write frozen_rule.txt."
	@echo "After freezing, run: make adaptive"

profile: heat
	python3 scripts/profile_5.py

plots:
	python3 scripts/plot_5.py

clean:
	rm -f heat

# Deliberately preserve raw evidence by default. Use only if you truly want to erase results.
distclean: clean
	rm -f results/correctness/task5.csv results/scaling/raw.csv results/scaling/summary.csv
	rm -f results/break_even/raw.csv results/break_even/summary.csv results/break_even/frozen_rule.txt
	rm -f results/adaptive/raw.csv results/adaptive/summary.csv results/environment.txt
	rm -f results/profiling/*.txt perf/*.txt plots/*.png plots/*.csv
