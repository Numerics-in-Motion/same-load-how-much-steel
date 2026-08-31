"""Fix the load. How much steel does each shape need?

    python -m pip install -r requirements.txt
    python reproduce.py                 # about a minute
    python reproduce.py --no-check      # run without the release gate

Four steel shapes -- a square box, a round tube, an I-section and a solid rod
-- each 3.0 m long, pinned at both ends, each out of straight by one part in a
thousand.

Every earlier study on this rig gave them the SAME STEEL and asked which was
strongest. This one turns the question around, which is the direction design
actually runs in: fix the load, and ask what each shape costs.

THE TARGET

930,660 N -- the load the box reaches on its own. Each shape is then scaled
GEOMETRICALLY, every dimension by the same factor, until its own first-yield
load equals that. Area goes as lambda^2 and second moment as lambda^4, which
is what a catalogue does: the next size up is the same shape, larger.

THE ANSWER

    box            x1.00 steel     94 kg     170.0 mm square
    hollow tube    x1.03           97 kg     172.7 mm diameter
    i-section      x1.72          162 kg     236.1 deep x 118.1 wide
    solid rod      x2.04          192 kg     101.9 mm diameter

The ranking does NOT reverse. Box, tube, I, rod, in both directions -- and at
every target from 200 kN to 2000 kN, which this script re-solves.

AND THE SIZES GO THE OTHER WAY

The rod finishes as the smallest column of the four. It fits inside 36 % of
the footprint the box needs, and it needs twice the steel. That is the answer
to "compare the section sizes AND the amount of material": the two go in
opposite directions.

WHY

The radius of gyration, `r = sqrt(I/A)`: 67.0, 58.3, 28.7, 25.5 mm. It is the
distance at which all of a section's steel could sit, in two points, for the
same stiffness. Steel packed near the centre of a column barely holds it up,
and a solid rod packs nearly all of it there.

WHY x2.04 IS NOT A PROPERTY OF THE ROD

It is a property of the target. At 200 kN the rod needs x3.30; at 2000 kN it
needs x1.54. A light target wants a small section, a small section is slender,
and a slender column is decided by buckling -- where shape is everything. A
heavy target wants a fat section, and a fat section approaches its squash
load, which only cares about area.

THE ONE THING THAT MAKES ANY OF THIS SOLVABLE

`run_nonlinear_column` reports the first load rung PAST yield, so its answer is
high by up to one rung. That is invisible on a fine ramp and fatal here: an
inverse problem runs the forward solve hundreds of times and bisects on it, and
bisection on a quantised function does not converge.

Interpolating in stress between the rungs removes it. The box's answer moves by
half a newton across a 25-fold refinement of the ramp, which is why everything
here runs at 400 load steps and still lands on its target to 4e-10.

LIMITS

First yield of the combined axial-plus-bending stress in a 2D model. NOT
collapse, and NOT a code capacity. No local buckling, no torsional or
flexural-torsional buckling, no residual stress, no corner radii, no welds --
all of them make a real column worse. The ratios are specific to a 3.0 m member
at L/1000. And mass is not price.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "column"))

import inverse_design as inv                                   # noqa: E402
from column_fem import analytical_imperfect_capacity           # noqa: E402
from column_geometry import build_column                       # noqa: E402
from local_buckling import classify                            # noqa: E402
from materials import Material                                 # noqa: E402
from utils import load_config                                  # noqa: E402

REF = os.path.join(HERE, "reference", "reference_canonical.json")
ORDER = ("box", "hollow_tube", "i_section", "solid_circle")
LABEL = {"box": "box", "hollow_tube": "hollow tube",
         "i_section": "i-section", "solid_circle": "solid rod"}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gate(label, ok, detail=""):
    print("   [%s] %s%s" % ("PASS" if ok else "FAIL", label,
                            ("   %s" % detail) if detail else ""))
    return bool(ok)


def check_sources(ref):
    ok = True
    for mod, want in sorted(ref["source_sha256"].items()):
        got = sha(os.path.join(HERE, "column", mod + ".py"))
        if got != want:
            print("       %s.py differs: %s != %s" % (mod, got[:12], want[:12]))
            ok = False
    ok &= sha(os.path.join(HERE, "config.json")) == ref["config_sha256"]
    return gate("the shipped solver is byte-identical to the one that "
                "produced the reference", ok,
                "%d files" % (len(ref["source_sha256"]) + 1))


def elements(kind, s):
    if kind == "box":
        return [("wall", s["b_inner"] / s["t"], "hss_wall")]
    if kind == "hollow_tube":
        return [("shell", s["D"] / s["t"], "round")]
    if kind == "i_section":
        return [("web", s["h_web"] / s["t_w"], "i_web"),
                ("flange", (s["b_f"] / 2.0) / s["t_f"], "i_flange")]
    return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true",
                    help="run without comparing to the frozen reference")
    a = ap.parse_args(argv)
    t0 = time.time()

    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    cfg = load_config(os.path.join(HERE, "config.json"))
    g, m = cfg["geometry"], cfg["material"]
    mat = Material(m["name"], m["youngs_modulus_pa"], m["poisson_ratio"],
                   m["density_kg_m3"], m["failure_stress_pa"])
    E, fy, rho, L = (m["youngs_modulus_pa"], m["failure_stress_pa"],
                     m["density_kg_m3"], g["length_m"])
    scale = inv.shapes_from_config(cfg)["scale"]
    n = int(ref["n_load_steps"])

    print("Fix the load. How much steel does each shape need?")
    print("   %.1f m, pinned, out of straight by L/%d, %s\n"
          % (L, round(1.0 / g["imperfection_ratio"]), m["name"]))

    # -- the interpolation, which everything below depends on --------------
    coarse, _ = inv.capacity("box", scale("box", 1.0), cfg, mat, n)
    fine, _ = inv.capacity("box", scale("box", 1.0), cfg, mat,
                           int(ref["n_load_steps_fine"]))
    drift = abs(fine - coarse) / fine
    print("   the interpolated first-yield load, at two ramp resolutions")
    print("      %6d steps   %11.1f N" % (n, coarse))
    print("      %6d steps   %11.1f N   drift %.2e\n"
          % (int(ref["n_load_steps_fine"]), fine, drift))

    target = coarse

    # -- the inverse --------------------------------------------------------
    print("   scaling each shape until it reaches %.0f kN\n" % (target / 1e3))
    print("      %-13s %7s %10s %7s %9s %8s %7s"
          % ("shape", "lambda", "area m2", "steel", "kg/m", "3 m mass", "L/r"))
    rows = []
    for k in ORDER:
        r = inv.steel_for_load(k, scale, target, cfg, mat, n, iters=34)
        r["mass_per_m"] = r["area"] * rho
        rows.append(r)
    base = rows[0]["area"]
    for r in rows:
        r["steel"] = r["area"] / base
        print("      %-13s %7.4f %10.6f %6.2fx %9.1f %7.1f kg %7.1f"
              % (LABEL[r["kind"]], r["lam"], r["area"], r["steel"],
                 r["mass_per_m"], r["mass_per_m"] * L, r["slenderness"]))

    # -- the sizes, both ways ----------------------------------------------
    print("\n   and the sizes, which go the other way")
    print("      %-13s %11s %14s %10s %9s"
          % ("shape", "outer mm", "footprint mm2", "vs box", "r mm"))
    box_env = None
    for r in rows:
        s = r["section"]
        env = (s["h"] * s["b_f"] if r["kind"] == "i_section"
               else r["outer"] ** 2)
        r["envelope"] = env
        if box_env is None:
            box_env = env
        print("      %-13s %11.1f %14.0f %9.2f %9.1f"
              % (LABEL[r["kind"]], r["outer"] * 1e3, env * 1e6, env / box_env,
                 r["radius_of_gyration"] * 1e3))

    # -- the curve ----------------------------------------------------------
    print("\n   steel needed at other targets (box = 1.00)")
    print("      %-9s %8s %8s %8s %8s" % ("target", "box", "tube", "I", "rod"))
    curve, crossed = [], False
    for t_kn in ref["curve_targets_kn"]:
        got = {k: inv.steel_for_load(k, scale, t_kn * 1e3, cfg, mat, n,
                                     iters=30)["area"] for k in ORDER}
        ar = [got[k] for k in ORDER]
        if not all(ar[i] < ar[i + 1] for i in range(3)):
            crossed = True
        curve.append({"target_kn": t_kn,
                      "ratio": {k: got[k] / got["box"] for k in ORDER}})
        print("      %-9s %8.2f %8.2f %8.2f %8.2f"
              % ("%d kN" % t_kn, 1.0, got["hollow_tube"] / got["box"],
                 got["i_section"] / got["box"], got["solid_circle"] / got["box"]))

    # -- the release gate ---------------------------------------------------
    print()
    if a.no_check:
        print("   (release gate skipped)")
        return 0

    ok = check_sources(ref)

    ok &= gate("the interpolated answer is independent of the ramp", drift < 1e-5,
               "drift %.2e over a %dx refinement"
               % (drift, ref["n_load_steps_fine"] // n))

    worst = max(abs(r["error"]) for r in rows)
    ok &= gate("every shape lands on the target", worst < 1e-4,
               "worst %.2e" % worst)

    # the design family really is geometric
    fam = 0.0
    for k in ORDER:
        a1, a2 = scale(k, 1.0), scale(k, 1.7)
        fam = max(fam,
                  abs(a2["area"] / a1["area"] - 1.7 ** 2) / 1.7 ** 2,
                  abs(a2["I_min"] / a1["I_min"] - 1.7 ** 4) / 1.7 ** 4,
                  abs(a2["outer_dim"] / a1["outer_dim"] - 1.7) / 1.7)
    ok &= gate("area goes as lambda^2, second moment as lambda^4", fam < 1e-9,
               "worst %.2e" % fam)

    # every plate element non-slender, parent and scaled
    slender, margin = [], 1e9
    for r in rows:
        for lam, tag in ((1.0, "parent"), (r["lam"], "scaled")):
            for name, ratio, key in elements(r["kind"], scale(r["kind"], lam)):
                c = classify(key, ratio, E, fy)
                margin = min(margin, c["margin"])
                if c["slender"]:
                    slender.append("%s %s (%s)" % (r["kind"], name, tag))
    ok &= gate("every plate element, parent and scaled, is non-slender",
               not slender, "worst margin x%.2f" % margin)

    ok &= gate("the steel ordering holds at every target on the sweep",
               not crossed, "%d targets, no crossing" % len(curve))

    rod = [r for r in rows if r["kind"] == "solid_circle"][0]
    ok &= gate("the rod is smallest by outer dimension AND by footprint, "
               "and needs the most steel",
               rod["outer"] == min(r["outer"] for r in rows)
               and rod["envelope"] == min(r["envelope"] for r in rows)
               and rod["area"] == max(r["area"] for r in rows),
               "%.1f mm, %.0f%% of the box's footprint, x%.2f steel"
               % (rod["outer"] * 1e3, 100 * rod["envelope"] / box_env,
                  rod["steel"]))

    # the ASSEMBLY check -- a closed form that reads the same inputs, so it
    # checks the element/geometric stiffness and the Newton loop, NOT the
    # physics. See README.
    gap = 0.0
    for r in rows:
        col = build_column(r["kind"], r["section"], L, int(g["n_elements"]),
                           float(g["imperfection_ratio"]))
        p = analytical_imperfect_capacity(
            E, col.inertia, col.area, col.fibre_c, L,
            col.imperfection_amplitude, fy, 1.0)
        gap = max(gap, abs(r["achieved"] - p) / p)
    ok &= gate("the P-Delta assembly agrees with the closed form", gap < 1e-4,
               "worst %.4f %%" % (100 * gap))

    # and against the frozen numbers
    dev = 0.0
    for r, want in zip(rows, ref["shapes"]):
        assert r["kind"] == want["kind"]
        dev = max(dev, abs(r["area"] - want["area_m2"]) / want["area_m2"])
    ok &= gate("every number matches the frozen reference", dev < 1e-9,
               "worst %.2e" % dev)

    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump({"target_n": target,
                   "shapes": [{"kind": r["kind"], "lambda": r["lam"],
                               "area_m2": r["area"], "steel": r["steel"],
                               "mass_per_m": r["mass_per_m"],
                               "mass_total_kg": r["mass_per_m"] * L,
                               "outer_m": r["outer"],
                               "envelope_m2": r["envelope"],
                               "radius_of_gyration_m":
                                   r["radius_of_gyration"],
                               "slenderness": r["slenderness"],
                               "achieved_n": r["achieved"]} for r in rows],
                   "steel_versus_target": curve}, f, indent=1)

    print("\n   %s in %.1f s" % ("ALL GATES PASS" if ok else "GATES FAILED",
                                 time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
