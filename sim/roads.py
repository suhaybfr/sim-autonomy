"""Road factory: a random closed track by seed, or a real OpenStreetMap road (open, start -> end) by key.

    make_road(7)                         -> random track seed 7 + randomly placed signs
    make_road("osm:b500_black_forest")   -> built by data/osm_roads.py (held-out TEST road: never used for training)
"""
from sim.track import Track
from sim.world import World

OSM_ROADS = ("thamarassery_ghat", "b500_black_forest")


def make_road(spec):
    spec = str(spec)
    if spec.startswith("osm:"):
        from data.osm_roads import load_road
        return load_road(spec[4:])
    tr = Track(int(spec))
    return tr, World(tr)
