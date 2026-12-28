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

## Bending and buckling

Warp and weft bend values apply along the threads. The buckling settings
are estimates of how readily tight bends sharpen. Taffeta uses 1, denim
0.95, jersey knit and silk satin 0. The threshold of 32 m⁻¹ keeps broad
curves firm while letting a tight fold turn sharply. The
[solver notes](../native/README.md#mixed-fabrics) give the calculation.

On a 40 mm overhang with 4 mm spacing, the first free row turned 66° for
taffeta, 50° for denim, 40° for jersey knit and 33° for silk satin. A test
cloth with identical stretch in both directions and 180 and 3 µN·m warp
and weft bending dropped 37.5 mm across the grain and 12.1 mm on the bias.

Those measurements use a regular test grid. In a pattern with straight
sides, the mesh rows follow the first outline edge when it has at least
one sample between its ends. Drafting the whole cut and its grain at
another angle turns the rows with it. Changing Grain alone keeps the rows
in place. For parallel, fully folded pleats, rows run across the folds
so they stay in place when the first edge moves to the opposite hem.
Other cuts with curves or short first segments keep the pattern's local axes.
Different triangle layouts and particle spacings can change a tight fold.

## Drape and stretch checks

`tests/measure_fabric_drape.py` holds a 30 cm circle flat on an 18 cm disk.
The drape coefficient is the projected cloth area outside the disk divided
by the flat annulus area. A low coefficient means the cloth hangs close to
the disk. Bending length uses the mean of warp and weft bending rigidity
divided by weight per area, raised to the one-third power.

The library pictures and the tables below use the same sample and
solver version 42, with directional bending and buckling.
The grid follows the yarns at about 10 mm intervals, with a ring of fixed edges around the
plate. The cloth starts with shallow waves. A second support holds the
hem at plate height while the cloth settles. Then the support comes away
and the cloth settles again under its own weight. Only the plate stays
fixed. We count the pixels of cloth outside the disk in a 600 × 600
overhead view. A gap over the plate has no effect on the count.

The pictures show each fabric's color, roughness and metallic under fixed lights.
Ordinary garments use time steps so they can move while you work. A
two-second snapshot can show a very different order. See the
[strip measurements](../native/DRAPE.md).

| Fabric | Bending length (cm) | Drape (%) | Folds |
| --- | ---: | ---: | ---: |
| Cotton Poplin | 1.7 | 43.5 | 6 |
| Cotton Voile | 1.5 | 48.8 | 8 |
| Silk Satin | 1.4 | 43.0 | 6 |
| Crepe de Chine | 1.1 | 27.7 | 8 |
| Chiffon | 1.4 | 42.5 | 8 |
| Organza | 2.6 | 80.8 | 4 |
| Taffeta | 1.8 | 57.9 | 8 |
| Linen | 1.9 | 55.4 | 6 |
| Wool Suiting | 1.6 | 49.9 | 12 |
| Cotton Twill | 2.0 | 60.5 | 8 |
| Denim | 2.1 | 54.8 | 8 |
| Corduroy | 1.7 | 48.7 | 10 |
| Canvas | 2.9 | 87.1 | 4 |
| Wool Coating | 2.5 | 72.5 | 6 |
| Jersey Knit | 1.2 | 29.5 | 8 |
| Rib Knit | 1.1 | 25.1 | 8 |
| French Terry | 1.2 | 27.1 | 10 |
| Sweater Knit | 1.4 | 35.0 | 10 |
| Leather | 2.8 | 89.5 | 8 |
| Lambskin | 2.5 | 82.4 | 8 |
| Suede | 2.2 | 73.6 | 6 |
| Fleece | 1.8 | 55.6 | 8 |
| Velvet | 1.8 | 56.8 | 8 |
| Lace | 1.6 | 47.0 | 10 |
| Tulle | 2.5 | 85.5 | 8 |
| Ripstop Nylon | 1.8 | 67.0 | 6 |
| Rain Shell | 2.6 | 85.8 | 6 |
| Softshell | 2.4 | 79.1 | 6 |
| Quilted Padding | 4.2 | 96.5 | 6 |
| Neoprene | 3.7 | 90.8 | 4 |

### Starting shape

Run with `-- order` to compare the same six samples from five starts.
The two sets of waves have different phases. The hanging starts drop
the hem 48 mm and bring it in 24 mm before the support lifts it. The
last start adds the first set of waves to that shape. The numbers are
percentages.

| Start | Crepe de Chine | Jersey Knit | Cotton Poplin | Denim | Canvas | Leather |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 27.65 | 29.51 | 43.54 | 54.81 | 87.07 | 89.53 |
| waves | 27.65 | 29.51 | 43.54 | 54.81 | 87.07 | 89.53 |
| waves 2 | 27.65 | 29.51 | 43.54 | 54.81 | 87.07 | 89.53 |
| hanging | 27.65 | 29.51 | 43.54 | 54.81 | 87.07 | 89.53 |
| hanging with waves | 27.65 | 29.51 | 43.54 | 54.81 | 87.07 | 89.53 |

All five starts agree to two decimal places with this support and release
procedure. Releasing cloth directly from different folds can leave it in
different stable shapes. Canvas and leather are still close. Grid spacing
also affects the results, so a swatch cannot predict small differences
between bolts.

### Comparison with measured cloth

Run with `-- lab` for the seven samples from D. The previous two-second
test gave 15–29%. The settled test gives 29–95%. It still overestimates
the drape coefficient of several light fabrics and produces too few folds
for the two interlocks. The lab inputs are approximate and share an
estimated stretch stiffness of 2,000 N/m in both directions.

| Lab fabric | Bending length (cm) | Lab drape (%) | Drape (%) | Lab folds | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interlock K1 | 0.9 | 12 | 29 | 15 | 4 |
| Interlock K2 | 1.1 | 12 | 29 | 15 | 10 |
| Viscose W1 | 1.5 | 27 | 53 | 8 | 14 |
| Plain W2 | 1.5 | 30 | 55 | 8 | 14 |
| Plain W4 | 1.8 | 35 | 57 | 8 | 4 |
| Cotton W5 | 2.3 | 80 | 76 | 3 | 8 |
| Twill W3 | 3.5 | 86 | 95 | 3 | 4 |

### Stretch

The hanging-strip check uses a 5 × 20 cm strip, held across its top, with
9.81 N/m hung from its bottom. This keeps the soft knits below the solver's
strain limit. The small-strain comparison is
`strain = (bottom load + density × gravity × length / 2) / stretch stiffness`.
The script measures both grain directions. A 49 N/m trial agreed closely for
wovens, but ran into the strain limit for Rib Knit and Sweater Knit; use the
lighter load for comparing them.
