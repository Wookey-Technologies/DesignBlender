# Solver time on garments (#38)

Library 28 at e8f2508 → 29 before review. Blender 5.3.1, M4 Max, one solver thread.
The builds took turns every ten steps, reversing order each time. Timings
include stepping and reading positions, excluding setup. Other jobs competed
for CPU time. For example, the trousers took 2.65 times as much CPU time
on the old build and 3.18 times as much elapsed time. All sampled positions
matched bit for bit, and the drapes stopped on the same steps.

| Job | CPU ms/step | Wall ms/step | Steps | CPU s | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| T-shirt 26 mm | 105.5 → 32.5 | 108.6 → 33.3 | 1801 | 190.0 → 58.5 | 195.7 → 60.0 |
| T-shirt 45 mm | 11.7 → 4.7 | 11.7 → 4.7 | 1441 | 16.9 → 6.8 | 16.9 → 6.8 |
| T-shirt 27.4 mm | 1184.2 → 318.9 | 1335.9 → 357.2 | 3601 ‡ | 4264.2 → 1148.4 | 4810.7 → 1286.2 |
| 27.4 mm, gravity on | 1154.5 → 302.9 | 1282.3 → 334.4 | 2401 ‡ | 2772.0 → 727.2 | 3078.9 → 803.0 |
| Hooded jacket | 328.1 → 128.4 | 736.8 → 298.1 | 961 | 315.3 → 123.4 | 708.1 → 286.5 |
| Trial trousers¹ | 813.4 → 307.1 | 1409.8 → 443.1 | 1441 | 1172.1 → 442.6 | 2031.5 → 638.5 |
| Female shirt | 232.9 → 183.6 | 255.6 → 204.8 | 1741 | 405.5 → 319.6 | 444.9 → 356.5 |
| Male shirt | 243.5 → 192.4 | 266.7 → 211.3 | 1921 | 467.7 → 369.6 | 512.3 → 406.0 |
| Rotated shirt | 249.3 → 195.3 | 274.0 → 217.5 | 1621 | 404.1 → 316.6 | 444.1 → 352.6 |
| Lined shell | 25.0 → 10.6 | 29.9 → 12.9 | 901 | 22.5 → 9.5 | 26.9 → 11.6 |
| Two tops | 145.1 → 132.0 | 354.7 → 322.3 | 1781 | 258.4 → 235.1 | 631.7 → 574.1 |
| Arm tube | 262.0 → 173.3 | 295.6 → 194.0 | 366 | 95.9 → 63.4 | 108.2 → 71.0 |
| Walking trousers | 481.0 → 450.3 | 893.4 → 838.3 | 171 † | 82.2 → 77.0 | 152.8 → 143.4 |
| Clipped corner | 4.6 → 3.2 | 6.1 → 4.4 | 1681 | 7.7 → 5.4 | 10.2 → 7.4 |
| 15° dart | 18.0 → 12.4 | 24.6 → 16.8 | 541 | 9.8 → 6.7 | 13.3 → 9.1 |

¹ The 7,565-point trousers used seed 1 (up to 30 nm of noise) because of #226.

† Walking covers three frames at 24 fps, alternating per frame, with no
refused steps. Settled jobs ran at 120 Hz until sewn and below the usual
motion limit for every piece over 60 steps. The 1.5 s sewing ramp accounts
for about 181 steps. Most of the remaining steps let the cloth hang.
The two tops had 700 initial gravity-off steps. The tube used a 217,648-face
body and Fit to 103%. The order of Fit increments matters on both builds.

The 26 and 45 mm T-shirts used the closed form from the package tests.

‡ On the jacket mannequin the 27.4 mm T-shirt stretched badly and stayed
open through the indicated limits on both builds, with gravity after
240 steps or from the start. These two times cover failed attempts.

## Where time went

Contact search took about 88% of early sewing time on the jacket and
trousers. Version 29 reuses the list for rest neighbors. During sewing it
keeps pairs out to twice the search radius and rebuilds after half a radius
of travel. Narrow lists worked better on free sheets. A separate travel
check per pair cost more on the outfit.

On dense bodies the solver skips empty rows and counts motion bounds over
the movable range. The local solve reuses hinge energies during line search
and skips inactive stretch calculations. More threads helped walking but
often slowed small jobs.

The clipped corner and 15° dart already fell 0.947–0.948 m in half a
second on version 28 at 20, 10 and 5 mm spacing. Version 29 matched those
paths. See [the earlier measurements](SMALL_DETAILS.md).

## Sewing near a dense body

After the runs above, we combined the two searches for unlocked static
cloth. We also changed how single garments sew near a dense body. If over
three quarters of the saved pairs involve a fixed surface beyond both the
search radius and the narrow body band, the next search rebuilds the shorter
list. The travel limit drops to one eighth of the radius at the same time.

Two 36 × 18 cm panels started 6 cm apart, 14 mm above a 40,880-triangle
box, with 30 mm spacing and gravity off. With one thread, version 28 took
1.47 and 1.50 CPU seconds and the revised version 29 took 1.13 and 1.22
seconds in the same two runs. Positions matched at every step through
sewing at step 181. The first search still builds the wide list.

## Balance at the motion stop (#217)

Force is the norm of the free-point forces from `physicalBlock` divided by
the norm of their weights, using fresh contacts and zero slip. These ratios
exclude inertia and the extra recovery force Simulate adds above 1.1 stretch.
The next columns use the last step for friction and the 95th percentile
of individual zero-slip ratios. Static friction is unknown. The last two
columns give displacement after one more second of normal stepping.

| Job | Force / weight | With last slip | Point p95 | RMS mm | Max mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| T-shirt 26 mm | 26.475 | 26.661 | 9.757 | 1.127 | 10.542 |
| T-shirt 45 mm | 12.126 | 12.085 | 2.897 | 0.372 | 3.13 |
| Hooded jacket | 159.947 | 159.911 | 254.936 | 0.668 | 4.501 |
| Trial trousers¹ | 320.419 | 319.716 | 417.389 | 1.256 | 9.005 |
| Female shirt | 5457.65 | 5449.735 | 6284.419 | 1.047 | 10.216 |
| Male shirt | 6029.627 | 6012.719 | 2025.139 | 1.009 | 10.657 |
| Rotated shirt | 4063.643 | 4020.124 | 3181.116 | 1.239 | 25.39 |
| Lined shell | 1022.871 | 1022.784 | 875.601 | 0.679 | 1.814 |
| Two tops | 3846.674 | 3849.614 | 4341.015 | 0.875 | 6.564 |
| Arm tube | 20617.314 | 20617.313 | 48057.752 | 0.001 | 0.008 |
| Clipped corner | 1.169 | 1.135 | 3.103 | 0.382 | 2.775 |
| 15° dart | 95.292 | 95.292 | 208.016 | 0.805 | 2.211 |
