"""Install two fixed H16 tooth programs on each of three unchanged interiors."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from atompile import crossed_gears as a

from . import mixed_teeth as m

f, c, s = m.f, m.c, m.s


def recover(rule, plan):
    ref, ids, driver = m.base()
    if rule["body"][a.CONTROL] != m.BODY or list(m.MASKS) != rule["masks"]:
        raise ValueError("Different original body or mask labels")
    bodies = {a.CONTROL: ids}
    for name in a.NEW:
        key = rule["body"][name]
        parent = plan["nominees"][key]
        sites = np.asarray(parent["removed"], dtype=np.int64)
        if c.stamp(sites) != parent["carbon_sha256"] or parent["carbon_sha256"] != key:
            raise ValueError("Different carbon removal list")
        mesh = f.parts.Mesh(driver, c.Body(ref.part).build(sites).part)
        if f.describe(f.Rig(key, mesh)) != plan["roster"][key]:
            raise ValueError("Parent does not reconstruct on the original teeth")
        bodies[name] = s.to_original(ref, sites)
    return ref, driver, bodies


def cross(rule, plan, controls):
    ref, driver, bodies = recover(rule, plan)
    if f.settings()["span_A"] - driver.radius - 32.0 <= 10.2:
        raise ValueError("Insufficient clearance")
    drawings, meshes = {}, {}
    for code, word in a.PROGRAMS.items():
        program = m.decode(int(word, 4))
        teeth = m.tooth_cut(program)
        material = c.Body(teeth.part)
        s.verify_common(ref, teeth, material)
        if len(teeth.caps) != 320 or teeth.checks["deleted_carbons"] != 384:
            raise ValueError("Different tooth composition")
        surface = s.outside(teeth.part, 32)
        for body in a.BODIES:
            key = rule["body"][body]
            name = f"{body}-{code}"
            cut = material.build(s.in_part(teeth, bodies[body]))
            rotor = replace(cut.part, key=teeth.part.key + "." + key)
            if s.outside(rotor, 32) != surface:
                raise ValueError("Interior reached the contact surface")
            gear = m.Design(program, teeth, replace(cut, part=rotor), f.parts.Mesh(driver, rotor))
            q = dict(gear.description(), interior=key)
            if body == a.CONTROL and q != controls[code]:
                raise ValueError("Different original search drawing")
            drawings[name] = dict(q, word=word, name=name)
            meshes[name] = gear.machine
    a.check_geometry(drawings, controls["uniform"])
    return drawings, meshes
