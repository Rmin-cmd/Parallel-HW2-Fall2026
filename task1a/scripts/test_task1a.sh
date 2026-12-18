#!/usr/bin/env bash

set -e

echo "=================================="
echo "Task 1a serial solver tests"
echo "=================================="

echo
echo "--- 3x3, K=1 ---"
./heat serial  3 3 1 --print

echo
echo "Expected center value: 25"

echo
echo "--- 3x3, K=2 ---"
./heat serial  3 3 2 --print

echo
echo "Expected center value: 25"

echo
echo "--- 3x3, K=7 ---"
./heat serial  3 3 7 --print

echo
echo "Expected center value: 25"


echo
echo "--- 5x5, K=1 ---"
./heat serial  5 5 1 --print

echo
echo "Expected interior:"
echo "25 25 25"
echo " 0  0  0"
echo " 0  0  0"


echo
echo "--- 5x5, K=2 ---"
./heat serial  5 5 2 --print

echo
echo "Expected interior:"
echo "31.25 37.50 31.25"
echo " 6.25  6.25  6.25"
echo " 0.00  0.00  0.00"


echo
echo "--- rectangular tests ---"

./heat serial  5 7 1
./heat serial  5 7 2
./heat serial  5 7 7

./heat serial  35 37 1
./heat serial  35 37 2
./heat serial  35 37 7

echo
echo "=================================="
echo "Task 1a smoke tests finished."
echo "Inspect exact 3x3 and 5x5 values."
echo "=================================="
