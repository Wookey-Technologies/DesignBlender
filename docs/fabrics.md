# Where the built-in fabric values come from

The fabric library has 30 built-in fabrics. Their values are typical starting
points for each kind of cloth, not measurements of one product. This page lists
the published measurements that informed them, and identifies estimates.
No other program's preset table was read. The first eight fabrics (Cotton
Poplin, Linen, Silk Satin, Chiffon, Wool Suiting, Denim, Jersey Knit and
Leather) keep the values they always had, whatever this page says about the range.

## Reading the numbers

Textile labs mostly report the Kawabata (KES-F) tests, in other units.

| Value here | Lab value | Conversion |
| --- | --- | --- |
| Bend (µN·m) | B, gf·cm²/cm | × 98.07 |
| Shear (N/m) | G, gf/(cm·degree) | × 56.2 |
| Stretch (N/m) | Extension under load | Load per width divided by strain, at 98 N/m of load |
| Friction | MIU, the same number | Measured with metal on fabric; cloth on cloth usually grips more |

Cloth gets stiffer as it stretches. DesignBlender uses one number, so stretch
is taken at 98 N/m, the light load used by the FAST clothing tests.
Thickness is measured under a very light press.

## Sources

| Mark | Source | Used for |
| --- | --- | --- |
| L | C. Luible, *Study of mechanical properties in the simulation of 3D garments*, University of Geneva, 2008, [archive-ouverte.unige.ch/unige:688](https://archive-ouverte.unige.ch/unige:688) | Weight, thickness, stretch, shear, bend and friction of 42 fabrics |
| D | R. Sanad, *The measurement of drape for nonwoven and conventional textile fabrics*, University of Leeds, 2013, [etheses.whiterose.ac.uk/5046](https://etheses.whiterose.ac.uk/5046/) | Bend, drape coefficient and fold count of knits and wovens |
| S | Krishnaraj and others, goat suede, *Journal of the American Leather Chemists Association*, [article 3246](https://journals.uc.edu/index.php/JALCA/article/download/3246/2497/3717) | Thickness, bending length and drape of suede |
| G | Garment leather from sheep, [PMC8398511](https://pmc.ncbi.nlm.nih.gov/articles/PMC8398511/) | Thickness and drape of thin leather |
| T | Twill outerwear, [PMC12349057](https://pmc.ncbi.nlm.nih.gov/articles/PMC12349057/) | Weight, thickness and bend of twill |
| C | Coated and laminated clothing fabrics, [doi 10.1177/1528083712454154](https://doi.org/10.1177/1528083712454154) (summary only) | Bend of shells |
| N | Nylon fabrics, [PMC9773953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9773953/) | Weight and thickness of nylon |
| P | Potočić Matković and Salopek Čubrić, *Effects of Natural Ageing on the Dimensional, Mechanical, and Thermal Properties of Diving Neoprene*, 2026, [doi 10.3390/polym18202600](https://doi.org/10.3390/polym18202600) | Apparent density of neoprene sheets |

## Notes for each group

Ranges are measured samples. "Estimate" marks values with no measurement
behind them; they were placed between measured neighbors and checked by draping.

**Light wovens.** Shirt cotton 120 g/m², 0.6 mm, bend 3–6 µN·m, shear 21 N/m.
Polyester crepe 85 g/m², 0.25 mm, bend 0.7–1.6. Organza 25 g/m², 0.16 mm, bend
about 5, and stretch above 15,000 N/m, which is why it stands away from the body
at almost no weight. Taffeta 125 g/m², 0.33 mm, bend 6–8, shear 130 to 140 (all
L). Cotton Voile is an estimate between crepe and shirt cotton.

**Medium wovens.** Gabardine 175 g/m², 0.55 mm, bend 6–7 (L). Twill 227 g/m²,
0.52 mm, bend 36 along the warp and 9 across it (T). Measured linen, 250 g/m²
with bend 18–27 (L), is heavier than this library's Linen.

**Heavy wovens.** Denim 380 g/m², 1.6 mm, bend 17–39, shear 100. Corduroy
330 g/m², 1.8 mm, bend 12–18, shear 85. Overcoat wools 324 and 460 g/m²,
2.6 and 3.2 mm, bend 13–26 and 61–83, shear 30–34 (all L). Canvas is an
estimate: denim's weight, with a plain, tight weave that bends and shears less.

**Knits.** Single jersey 172 g/m², 1.2 mm, bend 0.7–1, shear 20–26, stretch
200–320 N/m. Lurex knit 215 g/m², bend 6–8, stretch 300–550, friction
0.28–0.42. Terry 288 g/m², 1.7 mm, bend 1.5 (all L). Interlocks 197 and
260 g/m², bend 2–2.5, drape 12%, about 15 folds (D). Rib Knit and Sweater Knit
are estimates. French Terry bends more than the measured terry, since sweatshirt
cloth is denser.

**Leather and suede.** Leather 815 g/m², 1.7 mm, bend 210–390, shear 1,740
(L). Garment sheepskin 0.64–0.96 mm, drape 47–70% (G). Goat suede 0.6 mm,
bending length 1.9–3.1 cm, drape 35–68% (S), which gives Suede's bend from its
weight. The weight and bend of Lambskin are estimates from G.

**Fleece and pile.** Fleece 250 g/m², 4 mm, stretch 850–2,700, shear 55,
friction 0.41; its bend could not be measured in L and is an estimate. Velvet
300 g/m², 1.9 mm, bend 11–22, shear 56, stretch 4,400 and above (L).

**Lace and mesh.** Warp-knit mesh 128 g/m², 0.5 mm, bend 2–2.6. Tulle
10 g/m², 0.3 mm, bend 2 and 27 in its two directions (L): stiff for its weight.
Lace, and Tulle at a common 20 g/m², are estimates.

**Technical shells.** Light outdoor weave 90 g/m², 0.2 mm, bend 2.6–4.5, shear
130, friction 0.15 (L). Nylons 30–150 g/m², 0.07–0.41 mm (N). Coated and
laminated shells bend at 7–67 µN·m (C). Rain Shell and Softshell sit inside
those ranges; their weights and shear are estimates.

**Stiff and padded.** Upholstery 600 g/m², 2.4 mm, bend 63–69 (L). No
measurement of quilted padding or of neoprene bending was found, so both are
estimates. Measured diving neoprene sheets have apparent densities of
183–305 kg/m³ (P). Neoprene's 600 g/m² at 2 mm is an estimate near the upper
end of that range, including its knit faces.

Thickness is often set lower than measured. Cloth thickness decides how small
the particle distance can be, and a lab's light press includes loose fuzz that
gives way in a seam or a fold.

## Drape and stretch checks

`tests/measure_fabric_drape.py` measures a 30 cm circle held flat on an 18 cm
disk, after two seconds at 1/120 s per step and 10 mm mesh spacing. The drape
coefficient is the projected cloth area outside the disk divided by the flat
annulus area. A low coefficient means the cloth hangs close to the disk.
Pictures use a larger circle and smaller support to make the folds easier to
see at thumbnail size. All pictures use the same starting waves, lights and
camera, with each fabric's own physical values, color and roughness.

| Fabric | Bending length (cm) | Simulated drape (%) | Hem waves |
| --- | ---: | ---: | ---: |
| Cotton Poplin | 1.7 | 37 | 4 |
| Cotton Voile | 1.5 | 38 | 4 |
| Silk Satin | 1.4 | 38 | 4 |
| Crepe de Chine | 1.1 | 41 | 4 |
| Chiffon | 1.4 | 42 | 4 |
| Organza | 2.6 | 44 | 4 |
| Taffeta | 1.8 | 37 | 4 |
| Linen | 1.9 | 38 | 4 |
| Wool Suiting | 1.6 | 34 | 4 |
| Cotton Twill | 2.0 | 28 | 4 |
| Denim | 2.1 | 30 | 4 |
| Corduroy | 1.7 | 28 | 4 |
| Canvas | 2.9 | 30 | 4 |
| Wool Coating | 2.5 | 36 | 4 |
| Jersey Knit | 1.2 | 12 | 11 |
| Rib Knit | 1.1 | 9 | 14 |
| French Terry | 1.2 | 15 | 5 |
| Sweater Knit | 1.4 | 13 | 8 |
| Leather | 2.8 | 11 | 10 |
| Lambskin | 2.5 | 12 | 11 |
| Suede | 2.2 | 14 | 10 |
| Fleece | 1.8 | 17 | 4 |
| Velvet | 1.8 | 33 | 4 |
| Lace | 1.6 | 25 | 4 |
| Tulle | 2.5 | 22 | 4 |
| Ripstop Nylon | 1.8 | 32 | 4 |
| Rain Shell | 2.6 | 22 | 4 |
| Softshell | 2.4 | 17 | 8 |
| Quilted Padding | 4.2 | 28 | 4 |
| Neoprene | 3.7 | 27 | 8 |

These results are not a validated textile calibration. The knitted samples
hang closely, but the fixture does not consistently rank the wovens and leather
as laboratory drape does. For example, the seven measured samples from D give
simulated coefficients of 15–29%, against published values of about 12–86%.
Starting from an already hanging shape or allowing longer settling changes the
answer substantially. In a 60-second trial Neoprene reached 91%, but Canvas
and Organza stayed near 51–54%. Fold counts are also sensitive to mesh spacing.
Physical drape ordering still needs solver calibration; the published values
above remain starting points for garment trials.

The hanging-strip check uses a 5 × 20 cm strip, held across its top, with
9.81 N/m hung from its bottom. This keeps the soft knits below the solver's
strain limit. The small-strain comparison is
`strain = (bottom load + density × gravity × length / 2) / stretch stiffness`.
The script measures both grain directions. A 49 N/m trial agreed closely for
wovens, but ran into the strain limit for Rib Knit and Sweater Knit; use the
lighter load for comparing them.
