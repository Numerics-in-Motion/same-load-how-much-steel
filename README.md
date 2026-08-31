# Same load. How much steel?

Four steel shapes — a square box, a round tube, an I-section and a solid rod —
each **3.0 m** long, pinned at both ends, each out of straight by one part in a
thousand.

Every earlier study on this rig gave them the **same steel** and asked which
was strongest. This one turns the question around, which is the direction
design actually runs in: **fix the load, and ask what each shape costs.**

```
python -m pip install -r requirements.txt
python reproduce.py
```

About two minutes.

## The question, stated exactly

The target is **930,660 N** — the load the box reaches on its own, so the
question is "match the winner".

Each shape is then scaled **geometrically**: every dimension by the same
factor λ, so area goes as λ² and second moment as λ⁴. That is what a catalogue
does — the next size up is the same shape, larger. λ is bisected until that
shape's own first-yield load equals the target.

**This is a choice, and it is not the only one.** You could instead hold each
outer dimension at its original value and grow only the wall. That answers a
narrower question — "how thick must *this* size be" — it cannot compare sizes
at all, because they never change, and it moves every width-to-thickness ratio
so the section is no longer the parent's in any local-buckling sense.
`inverse_design.py` provides both; this study uses the geometric one and says
so on screen.

## The answer

| shape | λ | area m² | steel | kg/m | 3 m column | L/r |
|---|---|---|---|---|---|---|
| **box** | 1.0000 | 0.004000 | **×1.00** | 31.4 | **94 kg** | 44.8 |
| hollow tube | 1.0160 | 0.004129 | ×1.03 | 32.4 | 97 kg | 51.4 |
| i-section | 1.3119 | 0.006884 | **×1.72** | 54.0 | 162 kg | 104.4 |
| solid rod | 1.4277 | 0.008153 | **×2.04** | 64.0 | **192 kg** | 117.8 |

**The ranking does not reverse.** Box, tube, I, rod — in both directions.

## And the sizes go the other way

| shape | outer dimension | footprint | vs the box | r |
|---|---|---|---|---|
| box | 170.0 mm | 170 × 170 = 28,900 mm² | 1.00 | 67.0 mm |
| hollow tube | 172.7 mm | 29,833 mm² | 1.03 | 58.3 mm |
| i-section | 236.1 mm | 236 × 118 = 27,880 mm² | 0.96 | 28.7 mm |
| **solid rod** | **101.9 mm** | **10,381 mm²** | **0.36** | **25.5 mm** |

**The rod is the smallest column of the four and needs the most steel.** It
fits inside 36 % of the space the box needs.

That is the whole answer to "compare the section sizes AND the amount of
material": **the two go in opposite directions.**

### "Size" is two quantities, and it matters which one you mean

By largest outer dimension the I-section is the biggest of the four, at
236 mm. By the footprint it has to fit inside, it is the *smallest of the three
hollow shapes* — 236 × 118 = 27,880 mm² against the box's 28,900.

So "the I-section is the largest section" is an artefact of measuring depth
only. A draft of this study said it; it was dropped. The rod's claim is the one
that survives **both** measures, which is why it is the one that gets made.

A second true line: **the I-section occupies essentially the same footprint as
the box (96 %) and needs 72 % more steel.**

## Why: the radius of gyration

`r = √(I/A)` is the distance at which all of a section's steel could sit, in
two points, for exactly the same stiffness.

**67.0, 58.3, 28.7, 25.5 mm.** That ordering is the answer's ordering. Steel
packed near the centre of a column barely holds it up, and a solid rod packs
nearly all of it there. The rod is small because it is dense, and it is heavy
for the same reason.

## ⚠️ ×2.04 is not a property of the rod. It is a property of the target.

`reproduce.py` re-solves the whole inverse at six targets. **Steel needed,
box = 1.00:**

| target | box | tube | i-section | rod | | L/r, box → rod |
|---|---|---|---|---|---|---|
| 200 kN | 1.00 | 1.13 | 2.72 | **3.30** | | 86.1 → 177.9 |
| 400 kN | 1.00 | 1.08 | 2.30 | 2.77 | | 65.8 → 148.3 |
| 600 kN | 1.00 | 1.05 | 2.01 | 2.41 | | 55.0 → 133.0 |
| **931 kN** | 1.00 | 1.03 | **1.72** | **2.04** | | 44.8 → 117.8 |
| 1400 kN | 1.00 | 1.02 | 1.50 | 1.75 | | 36.9 → 104.6 |
| 2000 kN | 1.00 | 1.02 | 1.35 | **1.54** | | 31.0 → 93.7 |

**The penalty for a bad shape more than halves across this range**, and the
mechanism is in the last column. A light target needs a small section, a small
section is slender, and a slender column is decided by buckling — where shape
is everything. A heavy target needs a fat section, a fat section approaches its
squash load, and a squash load depends only on area — where shape is nothing.

The ranking never crosses. That claim is now demonstrated over a ten-fold range
rather than asserted at the one point that suited it.

## ⚠️ The fix that makes an inverse problem solvable at all

`run_nonlinear_column` reports **the first load rung PAST yield**, so its answer
is high by up to one rung. On a fine ramp that is invisible. In an inverse
problem it is fatal: you run the forward solve hundreds of times and bisect on
it, and **bisection on a quantised function does not converge** — it stalls at
whatever rung the target happens to land in.

Interpolating linearly in stress between the last rung below yield and the
first above removes it:

| the box's first-yield load | |
|---|---|
| 400 load steps | **930,660.0 N** |
| 10,000 load steps | **930,660.5 N** |
| drift | **6.1 × 10⁻⁷** |

Half a newton across a 25-fold refinement. That is what lets this study run at
400 steps and still land on its target to **4 × 10⁻¹⁰**.

It also closes a gap that used to be reported as solver bias. Against the
closed-form Perry-Robertson value the first-crossed-rung answer sits about
**1.4 %** high at 400 steps; interpolated, at the same 400 steps, the gap is
**0.0004 %**.

## What `reproduce.py` checks

| gate | |
|---|---|
| the shipped solver is byte-identical to the one that produced the reference | 11 files |
| the interpolated answer is independent of the ramp | drift 6.1e-07 |
| every shape lands **on** the target | worst 4.0e-10 |
| area ∝ λ², second moment ∝ λ⁴ | worst 6.4e-16 |
| every plate element, parent and scaled, is non-slender | worst margin ×1.53 |
| the steel ordering holds at every target on the sweep | 6 targets, no crossing |
| the rod is smallest by **both** size measures and needs the most steel | ✓ |
| the P-Delta assembly agrees with the closed form | worst 0.0004 % |
| every number matches the frozen reference | 0.00e+00 |

**Two of these could have killed the study.** If the ordering had crossed
anywhere on the sweep, the crossing would have become the result and the
"ranking does not reverse" claim would have been withdrawn. If any element had
come out slender, local buckling would have been deciding this comparison
silently — and that is a different video.

### On the closed-form check

`analytical_imperfect_capacity` is Perry-Robertson, solved by bisection from
the section properties, sharing no code path with the P-Delta assembly.

**It is not an independent check of the physics.** It reads the same `E`, the
same `I`, the same fibre distance and the same imperfection, so a wrong section
property moves both together — this rig once agreed with itself to 0.35 % while
carrying a 13.6 % error in exactly that way. What it checks is the
**assembly**: whether the element stiffness, the geometric stiffness and the
Newton loop deliver what the closed form says they should.

## Every plate element is non-slender — classified, not asserted

Geometric scaling preserves `b/t`, but that on its own does not make local
buckling non-governing, so every element of every section is classified
against AISC 360 Table B4.1a at both the parent size and the scaled size:

| section | element | ratio | limit | |
|---|---|---|---|---|
| box | wall `b/t` | 25.86 | 39.60 | ×1.53 |
| hollow tube | shell `D/t` | 21.65 | 88.00 | ×4.06 |
| i-section | web `h/tw` | 18.88 | 42.14 | ×2.23 |
| i-section | flange `b/2tf` | 2.86 | 15.84 | ×5.54 |

## What this is not

* **First yield of the combined axial-plus-bending stress. Not collapse, and
  not a code capacity.** A real column carries past first yield; a real column
  is also reduced by residual stress, local buckling and local imperfections
  this model has no term for.
* **No torsional or flexural-torsional buckling.** The solver is a 2-D frame;
  "pinned" here does not define twist or warping restraint. **The I-section is
  the largest model risk in this study** for exactly that reason.
* **The imperfection is placed about the weak axis** (`I_min`, with the fibre
  distance paired to it). For the I-section that is the axis through the web,
  so the column sways in the flange-width direction — 118 mm, not the 236 mm
  depth. That is the conservative choice.
* **The ratios are specific to 3.0 m and to L/1000.** The length is fixed while
  the sections grow, so both `L/r` and `e/r` fall as 1/λ. That is a real part of
  the answer, not an artefact, but it is this member's answer.
* **Mass is not price.** Steel is not billed by the kilogram alone —
  fabrication, connections and availability often decide, and the cheaper
  column is not always the lighter one.

## Files

```
reproduce.py                        the driver and the release gate
config.json                         the geometry, material and solver settings
column/                             the solver, byte-identical to the canonical one
  inverse_design.py                 the inverse: interpolation, bisection, scaling
  column_fem.py                     P-Delta assembly, Newton loop, closed form
  column_geometry.py                meshing and the initial imperfection
  section_properties.py             the four sections, and the fibre/axis pairing
  local_buckling.py                 the AISC 360 Table B4.1a classification
  fem.py failure.py geometry.py materials.py utils.py
reference/reference_canonical.json  frozen BEFORE the copy, with source hashes
results/results.json                written by reproduce.py
```
