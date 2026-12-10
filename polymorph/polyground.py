"""Pair simulator state, local sensor data, and multilingual route instructions."""
from .polyworld import ACTIONS

DIRECTIONS = {
    "en": ACTIONS,
    "es": ("norte", "este", "sur", "oeste", "noreste", "suroeste", "portal"),
    "fr": ("nord", "est", "sud", "ouest", "nord-est", "sud-ouest", "portail"),
    "de": ("Norden", "Osten", "Süden", "Westen", "Nordosten", "Südwesten", "Portal"),
    "it": ("nord", "est", "sud", "ovest", "nord-est", "sud-ovest", "portale"),
    "pt": ("norte", "leste", "sul", "oeste", "nordeste", "sudoeste", "portal"),
}


def paired(world, language="en"):
    route = world.route()
    edges = world.edges(world.pos)
    action = route[0] if route else None
    return {"generator": "polyground-route-v1", "language": language,
            "seed": world.seed, "tick": world.time, "geometry": world.spec.geometry,
            "position": world.pos, "goal": world.goal, "observation": world.observe(),
            "graph": [{"direction": name, "destination": dest}
                      for name, dest in zip(ACTIONS, edges) if dest is not None],
            "action": action, "instruction": DIRECTIONS[language][action] if route else None,
            "next_position": edges[action] if route else None,
            "path": [DIRECTIONS[language][i] for i in route],
            "verification_status": ("current-topology oracle" if route else
                                    "goal reached" if world.success else "no path in current topology")}

