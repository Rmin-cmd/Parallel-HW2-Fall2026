CC = gcc

CFLAGS = -std=c11 -O2 -fopenmp \
         -ffp-contract=off -Wall -Wextra

LDLIBS = -lm

export OMP_DYNAMIC = FALSE
export OMP_PROC_BIND = close
export OMP_PLACES = cores

.PHONY: all test test-2a test-2b test-2c \
        sweep sweep-2a sweep-2b sweep-2c \
        profile profile-2a profile-2c \
        plots plots-2a plots-2b plots-2c \
        environment clean

all: heat

heat: heat.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: test-2a test-2b test-2c

test-2a: heat
	python3 scripts/test_2a.py

test-2b: heat
	python3 scripts/test_2b.py

test-2c: heat
	python3 scripts/test_2c.py

sweep: sweep-2a sweep-2b sweep-2c

sweep-2a: heat
	python3 scripts/sweep_2a.py

sweep-2b: heat
	python3 scripts/sweep_2b.py

sweep-2c: heat
	python3 scripts/sweep_2c.py

profile: profile-2a profile-2c

profile-2a: heat
	bash scripts/profile_2a.sh

profile-2c: heat
	python3 scripts/profile_2c.py

plots: plots-2a plots-2b plots-2c

plots-2a:
	python3 scripts/plot_2a.py

plots-2b:
	python3 scripts/plot_2b.py

plots-2c:
	python3 scripts/plot_2c.py

environment:
	bash scripts/environment.sh

clean:
	rm -f heat
