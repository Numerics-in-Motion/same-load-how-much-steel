"""Local buckling of the thin walls -- the mechanism every earlier study on
this rig disclosed as NOT MODELLED, computed here for the first time.

WHY THIS MODULE EXISTS

Five or more viewers, independently, across two platforms, pointed at the same
hole: a thin-walled section can buckle its own WALLS before the column as a
whole does anything. Every study on this rig stopped at first yield of the
combined axial-plus-bending stress and said so in writing. Nobody had ever put
a number on it.

THE PRIMARY CHECK IS A SLENDERNESS CLASSIFICATION, NOT A STRESS

A first version of this module compared the elastic plate stress
`sigma_cr = k pi^2 E / (12(1-nu^2)(b/t)^2)` against yield and reported ratios
like "4.32 times yield". **That was wrong and a design review said so.** A
plate whose elastic critical stress lands far above yield never gets near
elastic buckling -- it yields and redistributes first -- so the ratio is not a
margin and must not be quoted as one.

The defensible statement is the code-style classification: an element is
NON-SLENDER when its width-to-thickness ratio is below a limit built from
`sqrt(E / Fy)`, and a non-slender element gets no local-buckling reduction at
all. The limits used here follow AISC 360 Table B4.1a:

    rectangular HSS wall (stiffened)   b/t <= 1.40 sqrt(E/Fy)
    I-section web (stiffened)          h/t <= 1.49 sqrt(E/Fy)
    I-section flange (unstiffened)     b/t <= 0.56 sqrt(E/Fy)
    round HSS                          D/t <= 0.11 E/Fy

**Round tubes get the D/t rule, not a shell knockdown.** An earlier version
applied a NASA SP-8007 style knockdown of 0.2. That was also wrong: those
knockdowns are for buckling-critical thin shells, and an ordinary structural
tube at D/t = 22 against a limit of 88 is nowhere near that regime.

WHAT HAPPENS PAST THE LIMIT

A slender plate does not vanish at `sigma_cr`. The strips near its supported
edges keep carrying, and the classical von Karman result is that the effective
width is `b sqrt(sigma_cr / sigma)`. Capacity past the limit is therefore
computed from an EFFECTIVE SECTION, not by throwing the wall away.

ONE LIMIT STATE, CONSISTENTLY

Everything here is referred to the same limit state the rest of the rig uses:
**first yield of the combined axial-plus-bending stress**. The wall is checked
against the peak compressive stress the P-Delta solve actually produces --
not against `P/A`, which ignores the bending the imperfection causes.

STILL NOT MODELLED

Local imperfections, residual stresses from rolling and welding, corner radii,
welds, thickness tolerances, load introduction, and any interaction between
local and global buckling. They are compared here, not coupled.
"""
from __future__ import annotations

import math

# Plate buckling coefficients, uniform compression, long plate.
K_STIFFENED = 4.0      # both longitudinal edges supported (box wall, I web)
K_OUTSTAND = 0.43      # one edge supported, one free (I flange outstand)

# AISC 360 Table B4.1a non-slender limits, as coefficients on sqrt(E/Fy)
# except the round HSS rule, which is on E/Fy.
LIM_HSS_WALL = 1.40
LIM_I_WEB = 1.49
LIM_I_FLANGE = 0.56
LIM_ROUND_HSS = 0.11       # applies to E/Fy, not its square root


def slenderness_limit(kind, E, fy):
    """The width-to-thickness ratio at which an element becomes slender."""
    if kind == "round":
        return LIM_ROUND_HSS * E / fy
    coeff = {"hss_wall": LIM_HSS_WALL, "i_web": LIM_I_WEB,
             "i_flange": LIM_I_FLANGE}[kind]
    return coeff * math.sqrt(E / fy)


def classify(kind, ratio, E, fy):
    """Non-slender or slender, and how much room is left.

    This is the statement that can be defended. `margin` is the ratio of the
    limit to the actual, so 1.53 means "the wall could be half again as
    slender before any reduction applies" -- a statement about GEOMETRY, which
    is what the classification is, and not a claim about load.
    """
    lim = slenderness_limit(kind, E, fy)
    return dict(kind=kind, ratio=ratio, limit=lim,
                slender=bool(ratio > lim), margin=lim / ratio)


def plate_critical(E, nu, b, t, k=K_STIFFENED):
    """Elastic local buckling stress of a flat plate in uniform compression.

    Reported for the record and used for effective width. **Not a strength**
    where it lands above yield -- see the module docstring.
    """
    if t <= 0 or b <= 0:
        raise ValueError("plate needs positive width and thickness")
    return k * math.pi ** 2 * E / (12.0 * (1.0 - nu ** 2)) / (b / t) ** 2


def effective_width(b, t, sigma, E, nu, k=K_STIFFENED):
    """Von Karman effective width at an applied stress `sigma`.

    Below the critical stress the full width works. Above it, only the strips
    near the supported edges do, and the width that still works falls as
    `sqrt(sigma_cr / sigma)`.
    """
    scr = plate_critical(E, nu, b, t, k)
    if sigma <= scr:
        return b
    return b * math.sqrt(scr / sigma)


def box_from_area_and_width(area, B):
    """Wall thickness of a square box holding `area` at outer width `B`.

    A = B^2 - (B - 2t)^2 = 4Bt - 4t^2, solved for the thin root. This is the
    coupling the whole study turns on: hold the steel and widen the box, and
    the wall MUST get thinner.
    """
    disc = 16.0 * B * B - 16.0 * area
    if disc < 0:
        raise ValueError("a square box of width %.4f m cannot hold %.6f m2"
                         % (B, area))
    return (4.0 * B - math.sqrt(disc)) / 8.0


def box_effective_section(B, t, sigma, E, nu):
    """A square box's effective area and second moment at a stress `sigma`.

    All four walls are stiffened plates of the same clear width, so all four
    lose the same fraction. The two walls parallel to the bending axis lose
    material near mid-depth, where it contributes least to `I`; treating the
    loss as uniform is a simplification and is stated as one.
    """
    b = B - 2.0 * t
    beff = effective_width(b, t, sigma, E, nu, K_STIFFENED)
    frac = beff / b
    area_full = B * B - b * b
    inertia_full = (B ** 4 - b ** 4) / 12.0
    return dict(effective_fraction=frac,
                area=area_full * frac, inertia=inertia_full * frac,
                area_full=area_full, inertia_full=inertia_full,
                sigma_cr=plate_critical(E, nu, b, t, K_STIFFENED))


def width_where_wall_becomes_slender(area, E, fy, lo=None, hi=3.0):
    """The outer width at which a box wall crosses the code slenderness limit.

    This is the threshold that means something: past it a code applies a
    reduction. Found by bisection on the geometry, not assumed.
    """
    lim = slenderness_limit("hss_wall", E, fy)

    def margin(B):
        t = box_from_area_and_width(area, B)
        return lim - (B - 2.0 * t) / t

    if lo is None:
        lo = math.sqrt(area) * 1.02
    if margin(lo) < 0 or margin(hi) > 0:
        raise ValueError("the crossing is not bracketed by [%g, %g]" % (lo, hi))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if margin(mid) > 0:
            lo = mid
        else:
            hi = mid
    B = 0.5 * (lo + hi)
    t = box_from_area_and_width(area, B)
    return dict(B=B, t=t, slenderness=(B - 2.0 * t) / t, limit=lim)
