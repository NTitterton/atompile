"""Language interface. An adapter may only request a bounded search via this grammar."""

import json
import math

BRIEF_SYSTEM = (
    'Convert a bearing request into JSON with keys "shaft", "load_nn", "goal". '
    "For a nanotube (n,n) use A{n}x17. For (n,0) use Z{n}x11. "
    'Use "smooth" for low torque or "light" for fewer sleeve atoms. Return JSON only.'
)
ATOM_SYSTEM = (
    "Infer the missing site in a hydrocarbon machine. The five nearest sites are listed "
    "by element and distance in angstrom. Output the missing element and number of bonded "
    "neighbors as H1, C3 or C4. Output only the code."
)


def brief_json(shaft, load, goal):
    return json.dumps({"shaft": shaft, "load_nn": load, "goal": goal}, separators=(",", ":"))


def decode_request(text):
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {"shaft", "load_nn", "goal"}:
        raise ValueError("Malformed design request")
    if (
        not isinstance(data["shaft"], str)
        or data["goal"] not in ("light", "smooth")
        or type(data["load_nn"]) not in (int, float)
        or not math.isfinite(data["load_nn"])
        or not 1 <= data["load_nn"] <= 8
    ):
        raise ValueError("Expected load between 1 and 8 nN and a supported goal")
    return data


def site_prompt(symbols, distances):
    return "Missing site. Neighbors " + ", ".join(
        f"{s} {d:.3f}" for s, d in zip(symbols, distances, strict=True)
    )
