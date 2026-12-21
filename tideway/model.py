"""Quasi-static box pontoon. Units are metres, metric tonnes and degrees."""
from math import atan, degrees
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

L, B, DEPTH = 72, 28, 6
LIGHTSHIP, KG = 3500, 3
CAPACITY = 600
# Forward port, forward starboard, aft port, aft starboard
CORNERS = ((1, -1), (1, 1), (-1, -1), (-1, 1))
Tank = Annotated[float, Field(ge=0, le=CAPACITY)]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    vessel_t: float = Field(1800, ge=0, le=2600)
    forward_m: float = Field(6, ge=-10, le=10)
    starboard_m: float = Field(3, ge=-4, le=4)
    density: float = Field(1.025, ge=1, le=1.03)
    tanks: tuple[Tank, Tank, Tank, Tank] = (300, 300, 300, 300)


class Stream(Case):
    mode: Literal["demo", "drift", "external", "balance"] = "demo"


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    forward_port_m: float = Field(ge=0, le=10)


def solve(c: Case):
    mass = LIGHTSHIP + c.vessel_t + sum(c.tanks)
    volume = mass / c.density
    draft = volume / (L * B)
    kg = (LIGHTSHIP*KG + c.vessel_t*9 + sum(c.tanks)*1.5) / mass
    gm_roll = draft/2 + L*B**3/(12*volume) - kg
    gm_pitch = draft/2 + B*L**3/(12*volume) - kg
    mx = c.vessel_t*c.forward_m
    my = c.vessel_t*c.starboard_m
    for (x, y), t in zip(CORNERS, c.tanks):
        mx += 24*x*t
        my += 10*y*t
    sx, sy = mx/(mass*gm_pitch), my/(mass*gm_roll)
    corners = [draft + x*L/2*sx + y*B/2*sy for x, y in CORNERS]
    warnings = []
    if max(corners) >= DEPTH:
        warnings.append("Deck edge immersed")
    if min(corners) <= 0:
        warnings.append("Bottom emerged")
    if max(abs(sx), abs(sy)) > .087:
        warnings.append("Small-angle limit exceeded")
    return dict(mass_t=mass, draft_m=draft, corner_m=corners, tanks=c.tanks,
                heel_deg=degrees(atan(sy)), trim_deg=degrees(atan(sx)),
                freeboard_m=DEPTH-max(corners), warnings=warnings)


def balance(c: Case):
    """Keep total ballast fixed. Maximise the fraction of both moments cancelled."""
    mean = sum(c.tanks)/4
    dx = -c.vessel_t*c.forward_m/96
    dy = -c.vessel_t*c.starboard_m/40

    def candidate(fraction):
        base = [mean + fraction*(x*dx+y*dy) for x, y in CORNERS]
        # The checkerboard vector (+,-,-,+) changes neither mass nor first moments.
        lo = max(-base[0], base[1]-CAPACITY, base[2]-CAPACITY, -base[3])
        hi = min(CAPACITY-base[0], base[1], base[2], CAPACITY-base[3])
        if lo > hi:
            return None
        z = min(hi, max(lo, 0))
        return [min(CAPACITY, max(0, b+x*y*-z)) for b, (x,y) in zip(base, CORNERS)]

    target = candidate(1)
    if target is not None:
        return target, 1
    low, high = 0., 1.
    for _ in range(45):
        mid = (low+high)/2
        if candidate(mid) is None:
            high = mid
        else:
            low = mid
    return candidate(low), low
