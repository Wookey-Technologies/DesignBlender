# SPDX-License-Identifier: Apache-2.0
"""Built-in fabrics, in the order and groups the picker shows.

Typical starting values for each kind of cloth, not measurements of one
specific fabric. docs/fabrics.md lists the published ranges behind them.
"""

_FIELDS = ("density", "stretch_warp", "stretch_weft", "shear", "bend_warp", "bend_weft",
           "friction", "thickness", "buckling")
DEFAULT_ROUGHNESS = 0.8

# SI units: kg/m^2, N/m, N/m, N/m, N m, N m, friction, m, buckling.
# Last come linear RGB and the surface roughness of the fabric's material.
_GROUPS = {
    "Light Wovens": {
        "Cotton Poplin": (0.12, 3000, 3000, 25, 6e-6, 5e-6, 0.30, 0.0004, 0.50, (0.82, 0.80, 0.76), 0.8),
        "Cotton Voile": (0.065, 2500, 2200, 15, 2.5e-6, 2e-6, 0.28, 0.0003, 0.15, (0.50, 0.66, 0.74), 0.85),
        "Silk Satin": (0.09, 2500, 2000, 12, 3e-6, 2e-6, 0.20, 0.0003, 0.00, (0.76, 0.66, 0.58), 0.3),
        "Crepe de Chine": (0.085, 2700, 3000, 12, 1.6e-6, 8e-7, 0.22, 0.0003, 0.05, (0.55, 0.16, 0.20), 0.55),
        "Chiffon": (0.04, 1500, 1500, 6, 1e-6, 1e-6, 0.25, 0.0003, 0.05, (0.70, 0.65, 0.78), 0.7),
        "Organza": (0.03, 12000, 12000, 10, 5e-6, 5e-6, 0.20, 0.0002, 0.65, (0.80, 0.68, 0.44), 0.4),
        "Taffeta": (0.125, 15000, 15000, 130, 8.5e-6, 6e-6, 0.18, 0.0003, 1.00, (0.02, 0.20, 0.14), 0.35),
    },
    "Medium Wovens": {
        "Linen": (0.16, 4000, 3500, 25, 1.2e-5, 1e-5, 0.35, 0.0005, 0.60, (0.64, 0.56, 0.42), 0.85),
        "Wool Suiting": (0.26, 3000, 2500, 30, 1.2e-5, 9e-6, 0.35, 0.0006, 0.10, (0.10, 0.11, 0.13), 0.8),
        "Cotton Twill": (0.24, 5000, 3000, 60, 2.4e-5, 1.2e-5, 0.35, 0.0006, 0.55, (0.42, 0.31, 0.17), 0.8),
    },
    "Heavy Wovens": {
        "Denim": (0.40, 6000, 4500, 80, 4.5e-5, 3e-5, 0.40, 0.0010, 0.95, (0.06, 0.11, 0.26), 0.85),
        "Corduroy": (0.33, 5000, 3500, 80, 1.8e-5, 1.2e-5, 0.40, 0.0012, 0.45, (0.26, 0.12, 0.04), 0.9),
        "Canvas": (0.34, 8000, 7000, 150, 9e-5, 7e-5, 0.40, 0.0008, 0.75, (0.60, 0.52, 0.36), 0.85),
        "Wool Coating": (0.46, 3500, 2500, 30, 8e-5, 6e-5, 0.42, 0.0023, 0.15, (0.36, 0.22, 0.11), 0.95),
    },
    "Knits": {
        "Jersey Knit": (0.18, 400, 250, 60, 3e-6, 2.5e-6, 0.35, 0.0006, 0.00, (0.28, 0.36, 0.42), 0.8),
        "Rib Knit": (0.24, 300, 120, 45, 4e-6, 2.5e-6, 0.36, 0.0010, 0.00, (0.46, 0.50, 0.38), 0.85),
        "French Terry": (0.29, 600, 350, 35, 6e-6, 4e-6, 0.38, 0.0012, 0.05, (0.36, 0.37, 0.39), 0.9),
        "Sweater Knit": (0.35, 300, 150, 25, 1.2e-5, 8e-6, 0.42, 0.0020, 0.00, (0.62, 0.50, 0.34), 0.95),
    },
    "Leather and Suede": {
        "Leather": (0.70, 8000, 8000, 2000, 1.5e-4, 1.5e-4, 0.50, 0.0012, 0.45, (0.18, 0.08, 0.04), 0.45),
        "Lambskin": (0.45, 4500, 3500, 900, 7e-5, 6e-5, 0.45, 0.0008, 0.25, (0.02, 0.02, 0.025), 0.3),
        "Suede": (0.38, 3500, 2500, 500, 4.5e-5, 3.5e-5, 0.50, 0.0008, 0.20, (0.36, 0.22, 0.13), 0.95),
    },
    "Fleece and Pile": {
        "Fleece": (0.25, 2700, 850, 55, 1.6e-5, 1.1e-5, 0.42, 0.0024, 0.05, (0.42, 0.07, 0.05), 1.0),
        "Velvet": (0.30, 8000, 4400, 57, 2.2e-5, 1.1e-5, 0.40, 0.0016, 0.15, (0.16, 0.01, 0.05), 0.7),
    },
    "Lace and Mesh": {
        "Lace": (0.09, 900, 500, 15, 4e-6, 3e-6, 0.30, 0.0004, 0.10, (0.84, 0.78, 0.66), 0.75),
        "Tulle": (0.02, 3000, 1500, 60, 4e-6, 2e-6, 0.25, 0.0003, 0.45, (0.78, 0.46, 0.54), 0.6),
    },
    "Technical Shells": {
        "Ripstop Nylon": (0.055, 9000, 9000, 110, 3.5e-6, 3e-6, 0.16, 0.0002, 0.65, (0.80, 0.18, 0.02), 0.4),
        "Rain Shell": (0.16, 15000, 12000, 500, 3e-5, 2.5e-5, 0.20, 0.0004, 0.60, (0.72, 0.48, 0.02), 0.35),
        "Softshell": (0.30, 4000, 2500, 250, 4.5e-5, 3.5e-5, 0.28, 0.0012, 0.15, (0.03, 0.08, 0.10), 0.7),
    },
    "Stiff and Padded": {
        "Quilted Padding": (0.25, 4000, 4000, 120, 2e-4, 1.6e-4, 0.25, 0.0030, 0.05, (0.08, 0.14, 0.06), 0.45),
        "Neoprene": (0.60, 700, 600, 250, 3e-4, 3e-4, 0.45, 0.0020, 0.00, (0.04, 0.05, 0.16), 0.6),
    },
}

PRESETS = {
    name: dict(zip(_FIELDS, map(float, row[:-2])), color=row[-2])
    for group in _GROUPS.values() for name, row in group.items()
}
GROUPS = {group: tuple(rows) for group, rows in _GROUPS.items()}
ROUGHNESS = {name: row[-1] for group in _GROUPS.values() for name, row in group.items()}
# Surface metallic of the presets with a metallic sheen. The others use zero.
METALLIC = {"Silk Satin": 0.5}
