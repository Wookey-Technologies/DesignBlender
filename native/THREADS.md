# Solver threads

Measured on 2026-12-10: Apple M4 Max, 14 physical cores (10 performance,
4 efficiency), macOS arm64, Blender 5.3.1, Release build with strict floating point.
The original library at `dfe1c82` chose 14 participants, including the calling thread.

## Rule

`threads.h` chooses one budget when the garment starts, from its input points before sewing joins them:

| Points | Budget |
| --- | ---: |
| Below 32 | 1 |
| 32–47 | 2 |
| 48–63 | 4 |
| 64–2,047 | 8 |
| 2,048 or more | 10 |

Clamp that budget to `max(1, reported hardware concurrency - 2)`. Unknown concurrency
uses one. Thus 1- and 2-core machines use one thread; 4-core machines use at most two.
This Mac uses at most ten, leaving four cores for Blender and other work.
Explicit nonzero counts remain available through the existing C API. ABI version stays 9.

The executor stays in place to preserve the original scene alignment; automatic construction waits for the garment.

## Method

`tests/measure_threads.py` uses the held-band skirt at five spacings. It times
individual calls with `perf_counter`: 30 falling steps without seams, holds or a body;
up to 30 open-seam sewing steps on the body; and 30 draped steps after 12 warm-up steps.
Draped inputs restart from a fixed pose prepared with one thread, 240 steps after sewing.
Each count starts from identical inputs. Counts and size order rotate/reverse across three rounds;
only one measurement runs at once. Medians and p90s below pool the individual step times.

A background VM used about one core throughout; a fully idle machine was unavailable.
The quieter table uses the first two complete rounds (60 samples per cell). Another agent's
Blender tests began during the third; that entire round remains as `baseline_extra` in the
[series results](THREADS.csv), rather than mixing load conditions in the quieter comparison.
The CSV records all three load averages before every series; raw step samples are in `build/threads-*.json`.

All cells are **median/p90 milliseconds per step**. Old auto is 14; new auto uses the rule above.

Across the required fixed-count comparisons, the chosen budget is within 13.5%
of the best median and 14.6% of the best p90, including the competing-load cases.

## Quieter run

Sewing and draped cases use a 4,032-face cylinder; falling has no body.
The original count columns precede the scheduling change; new auto is separate validation under changing host load.

| Points | Phase | 1 | 2 | 4 | 6 | 8 | 10 | Old auto | New auto |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 514 | falling | 9.32/11.05 | 5.06/5.92 | 2.78/3.19 | 1.97/2.29 | 1.68/1.91 | 1.79/2.02 | 2.15/2.55 | 1.70/1.94 |
| 514 | sewing | 2.70/2.80 | 1.45/1.62 | 0.88/0.95 | 0.66/0.75 | 0.56/0.61 | 0.64/0.74 | 0.92/1.05 | 0.57/0.62 |
| 514 | draped | 6.32/11.98 | 3.55/6.72 | 2.10/3.94 | 2.10/3.58 | 1.45/2.63 | 1.70/2.76 | 2.47/3.83 | 1.52/2.65 |
| 1,492 | falling | 29.25/35.90 | 16.37/19.79 | 9.06/10.67 | 6.35/7.63 | 4.91/5.74 | 4.93/5.60 | 5.26/5.80 | 4.96/5.68 |
| 1,492 | sewing | 7.81/8.48 | 4.30/4.51 | 2.33/2.57 | 1.66/2.03 | 1.31/1.62 | 1.31/1.74 | 1.45/2.05 | 1.32/1.62 |
| 1,492 | draped | 29.79/32.67 | 16.78/18.26 | 9.48/10.78 | 6.89/8.20 | 5.84/7.06 | 5.44/6.59 | 5.99/7.80 | 5.87/7.23 |
| 4,982 | falling | 125.34/177.13 | 67.11/93.43 | 36.66/50.61 | 25.96/36.56 | 19.96/27.28 | 19.36/25.86 | 18.75/25.84 | 19.66/27.93 |
| 4,982 | sewing | 44.28/45.66 | 24.16/24.53 | 13.43/13.56 | 9.73/10.03 | 7.57/7.93 | 7.42/7.86 | 7.01/7.58 | 7.53/8.34 |
| 4,982 | draped | 73.94/104.35 | 40.62/56.87 | 22.53/31.67 | 15.68/22.80 | 12.69/18.10 | 12.57/17.35 | 12.28/17.57 | 13.36/18.05 |
| 15,072 | falling | 569.16/717.26 | 303.72/383.24 | 161.90/203.75 | 115.27/144.91 | 86.11/108.13 | 82.44/104.24 | 78.90/96.05 | 84.93/107.31 |
| 15,072 | sewing | 143.20/145.95 | 77.86/79.48 | 42.16/42.84 | 30.51/31.45 | 23.35/25.66 | 22.92/24.02 | 21.29/22.57 | 23.21/25.16 |
| 15,072 | draped | 229.11/327.34 | 120.38/169.76 | 65.60/92.52 | 46.92/66.07 | 36.83/53.94 | 35.03/50.01 | 33.16/49.02 | 35.23/52.40 |
| 40,114 | falling | 2018.25/2689.94 | 1074.55/1427.90 | 553.27/730.19 | 392.44/516.53 | 282.98/373.28 | 269.94/351.83 | 252.48/333.35 | 272.39/373.05 |
| 40,114 | sewing | 1004.84/1938.97 | 541.10/1039.12 | 278.44/531.14 | 199.25/378.20 | 144.18/268.67 | 134.71/251.82 | 128.25/234.90 | 138.25/252.23 |
| 40,114 | draped | 650.15/2509.33 | 350.37/1338.95 | 186.90/696.97 | 133.05/491.40 | 102.05/371.95 | 98.16/338.55 | 92.32/314.12 | 105.55/404.49 |

New auto was measured separately for three rounds after the scheduling change. CPU placement and background
work still widen the tails: the 40,114-point draped run medians were 103.3, 98.6, 122.3 ms.

## Four competing CPU workers

The same inputs were repeated three times with four additional bundled-Python CPU loops.
Workers confirm startup and remain running throughout each series. Rebuilt validation also shared the
machine with another agent's Blender run; per-series loads record those conditions.

| Points | Phase | 1 | 2 | 4 | 6 | 8 | 10 | Old auto | New auto |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 514 | falling | 9.79/11.52 | 5.16/6.03 | 2.80/3.21 | 2.51/2.87 | 2.43/2.84 | 2.57/3.39 | 2.88/3.56 | 2.81/14.40 |
| 514 | sewing | 2.81/3.17 | 1.45/1.75 | 0.85/0.95 | 0.81/0.90 | 0.83/1.03 | 0.88/1.15 | 1.08/1.30 | 1.01/2.33 |
| 514 | draped | 6.59/12.48 | 3.57/6.77 | 2.11/3.96 | 2.10/3.82 | 2.38/3.79 | 2.70/4.16 | 2.96/4.80 | 2.94/5.27 |
| 15,072 | falling | 589.11/745.18 | 307.93/387.70 | 160.24/202.85 | 127.21/160.63 | 115.00/145.05 | 119.59/144.10 | 112.18/137.94 | 121.18/156.99 |
| 15,072 | sewing | 149.36/151.10 | 78.24/79.56 | 41.77/42.68 | 34.02/36.81 | 31.15/34.56 | 30.83/33.47 | 29.78/34.07 | 32.37/37.24 |
| 15,072 | draped | 231.85/324.92 | 122.27/171.36 | 65.08/93.30 | 53.88/75.84 | 49.01/74.83 | 48.78/75.70 | 47.79/72.28 | 54.51/87.06 |

## Small folds and body size

Existing fold coupons were settled for 7,200 one-thread steps without gravity, then restarted
with 12 warm-up and 120 measured steps per count, three rounds. These locate the small-size cutoffs.

| Points | 1 | 2 | 4 | 6 | 8 | 10 | Old auto | New auto |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0.008/0.008 | 0.010/0.017 | 0.013/0.021 | 0.026/0.030 | 0.031/0.035 | 0.103/0.122 | 0.192/0.241 | 0.008/0.008 |
| 18 | 0.016/0.017 | 0.017/0.018 | 0.020/0.030 | 0.038/0.041 | 0.041/0.045 | 0.113/0.133 | 0.241/0.305 | 0.016/0.017 |
| 32 | 0.032/0.032 | 0.029/0.030 | 0.039/0.042 | 0.050/0.059 | 0.055/0.058 | 0.148/0.172 | 0.302/0.361 | 0.029/0.030 |
| 59 | 0.069/0.077 | 0.051/0.066 | 0.042/0.045 | 0.064/0.084 | 0.069/0.077 | 0.184/0.218 | 0.382/0.476 | 0.043/0.059 |

The same 72-, 132-, 250-, 514- and 4,982-point cloth and prepared drapes were also measured
with 252 and 4,032 body faces. Subdivision preserves the skin surface. Smaller skirts favored eight
threads with either body; the larger skirt's useful range stayed at eight to ten. Body size therefore
does not enter the rule. Per-count sewing and draped results for both bodies are in the CSV.

## Mixed-core scheduling

Blender's caller requests interactive priority (33) on this Mac; ordinary C++ workers start at default (21).
`thread_priority.h` requests user-initiated priority (25) for active simulation calls and workers on macOS.
It restores the previous class and relative priority afterward and preserves higher drawing priority.
Other platforms use no scheduling hint; actual core placement stays with the OS.

Three interleaved before/after rounds at 514, 4,982 and 15,072 points, with 4, 8 and 10 threads,
reduced the geometric mean of 27 median comparisons by 6.1%. At 4,982 points and ten threads,
draped median/p90 changed from 23.68/36.68 to 20.77/27.04 ms. Some medians regressed under
changing external load; this does not promise every scene becomes faster. All paired results are in the CSV.

The pool's spin, wake and batch behavior stays intact, including its 2,048-spin wait and broadcast
wakeups. The 59-point coupon's old automatic pool costs much more than four threads. Budgeting
removes that excess dispatch work. Parking and CPU affinity changes were not benchmarked.
A twelve-thread follow-up saw load averages above 40 and did not justify another size band.
Discarded overlapping validation remains labeled in the CSV; reported validation was rerun sequentially.

## Reproduce and verify

Run in background Blender with one Blender thread (`-b --factory-startup -t 1 --python-exit-code 1`).
Save the original library in `build/threads-before.dylib` before rebuilding to compare old auto.
Use `THREADS_LIBRARY=build/threads-before.dylib` for original-library runs; omit it for the current library.

```sh
# Append these arguments after --python tests/measure_threads.py --
--output build/threads-before.json
--sizes 500 15000 --competing --output build/threads-busy.json
--sizes 500 5000 --body-refinements 0 --output build/threads-body.json
--sizes 64 128 256 --output build/threads-small.json
--sizes 64 128 256 --body-refinements 0 --output build/threads-small-body.json
--fold 0.04 --steps 120 --output build/threads-fold-04.json
--fold 0.02 --steps 120 --output build/threads-fold-02.json
--fold 0.015 --steps 120 --output build/threads-fold-015.json
--fold --steps 120 --output build/threads-fold.json
--threads 0 --output build/threads-after.json
```

Native tests check every rule boundary, 0/1/2/4/14/32 reported cores, real session budgets,
deferred automatic workers and explicit counts. The body-skirt regression compares position bits,
sewing state and motion at startup, throughout sewing and 120 sewn drape steps for 1, 2, 3, 4, 6, 8, 10 and automatic threads.
No simulation equations, quality settings or tolerances change.

macOS checks also exercise caller and worker priority restoration and preservation of higher drawing priority.

Timing and UI validation: `scripts/test.sh` passed 884 tests, 0 skipped and 0 failed jobs in 132.5 s. The initial 878-test baseline took 132.7 s; the saved original library with the same 884-test suite took 137.5 s. Contended development runs ranged from 148.6 to 198.8 s. `scripts/test_ui.sh` passed all 125 tests (`UI TESTS PASSED`); the strengthened native checks also passed after review.

Other CPU models, real 1/2/4-core hardware and CPU affinity were not benchmarked; low-core budgets are unit-tested.
