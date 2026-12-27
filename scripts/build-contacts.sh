#!/bin/sh
set -eu
cd "$(dirname "$0")"/..
cc="${CC:-cc}"
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/gears/contact_checked.c -lm -o src/nanollm/gears/_contact.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/gears/trajectory.c -lm -o src/nanollm/gears/_trajectory.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/pairs.c -lm -o src/nanollm/_pairs.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/chain.c -lm -o src/nanollm/transmission/_chain.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/torque.c -lm -o src/nanollm/transmission/_torque.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/radial.c -lm -o src/nanollm/transmission/_radial.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/coupled.c -lm -o src/nanollm/transmission/_coupled.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/governor.c -lm -o src/nanollm/transmission/_governor.so
"$cc" -O3 -std=c11 -fPIC -shared -Wall -Wextra src/nanollm/transmission/free_idler.c -lm -o src/nanollm/transmission/_free_idler.so
