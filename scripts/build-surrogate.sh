#!/bin/sh
set -eu
cd "$(dirname "$0")"/..
cc="${CC:-cc}"
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra -Werror src/nanollm/gears/surrogate.c -lm -o src/nanollm/gears/_surrogate.so
