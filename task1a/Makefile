CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm

TARGET = heat
SOURCE = heat.c

.PHONY: all test heatmaps plots clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) $(SOURCE) -o $(TARGET) $(LDLIBS)

test: $(TARGET)
	./scripts/test_task1a.sh

heatmaps: $(TARGET)
	./heat serial 256 256 1 results/heat_256_k1.csv
	./heat serial 256 256 20 results/heat_256_k20.csv
	./heat serial 256 256 100 results/heat_256_k100.csv

plots:
	python3 scripts/plot_heatmaps.py

clean:
	rm -f $(TARGET)
