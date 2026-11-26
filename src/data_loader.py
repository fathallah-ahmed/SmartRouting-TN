"""
Data Loader Module for the Tunis Road Network

This module handles downloading and preprocessing OpenStreetMap data for Tunis, Tunisia.
It provides functions to load the road network graph and enrich it with routing costs.
"""

import json
import os
import pickle
import osmnx as ox
import networkx as nx
import numpy as np
from typing import Tuple, List, Dict

# Project root (folder containing src/), so default paths work from any directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(*parts: str) -> str:
    """Absolute path inside the project, e.g. project_path('data', 'tunis_graph.pkl')."""
    return os.path.join(PROJECT_ROOT, *parts)


# Default speed limits (km/h) for different road types when maxspeed is not available
DEFAULT_SPEEDS = {
    'motorway': 100,
    'motorway_link': 80,
    'trunk': 90,
    'trunk_link': 70,
    'primary': 70,
    'primary_link': 60,
    'secondary': 60,
    'secondary_link': 50,
    'tertiary': 50,
    'tertiary_link': 40,
    'residential': 40,
    'living_street': 20,
    'unclassified': 40,
    'service': 30,
}

# Road quality weights (higher is better quality)
ROAD_QUALITY = {
    'motorway': 1.0,
    'motorway_link': 0.95,
    'trunk': 0.9,
    'trunk_link': 0.85,
    'primary': 0.8,
    'primary_link': 0.75,
    'secondary': 0.7,
    'secondary_link': 0.65,
    'tertiary': 0.6,
    'tertiary_link': 0.55,
    'residential': 0.5,
    'living_street': 0.4,
    'unclassified': 0.5,
    'service': 0.4,
}


# ----------------------------------------------------------------------------- areas
# An "area" is a road network the agent can train on: the built-in city of Tunis, or any
# area added from the web page, either by OSM place name or by a centre + radius.
# User areas are stored in data/areas.json and their graphs in data/areas/<id>.pkl.

BUILTIN_AREAS = {
    'tunis': {'label': 'Tunis', 'kind': 'place', 'place': 'Tunis, Tunisia', 'cache': 'tunis_graph.pkl',
              'center': (36.8008, 10.1800), 'builtin': True},
}
MAX_AREA_KM2 = 400        # refuse place downloads larger than this (e.g. a whole country)
DEFAULT_POINT_RADIUS = 3000


def _areas_file() -> str:
    return project_path('data', 'areas.json')


def _load_user_areas() -> Dict:
    try:
        with open(_areas_file(), encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _save_user_areas(areas: Dict):
    os.makedirs(os.path.dirname(_areas_file()), exist_ok=True)
    with open(_areas_file(), 'w', encoding='utf-8') as f:
        json.dump(areas, f, indent=2, ensure_ascii=False)


class _AreaRegistry:
    """Dict-like view of all areas (built-in + user), re-read on every access."""

    def _all(self) -> Dict:
        return {**BUILTIN_AREAS, **_load_user_areas()}

    def __getitem__(self, key):
        return self._all()[key]

    def __contains__(self, key):
        return key in self._all()

    def __iter__(self):
        return iter(self._all())

    def items(self):
        return self._all().items()

    def get(self, key, default=None):
        return self._all().get(key, default)


CITIES = _AreaRegistry()  # kept name: callers use CITIES[area_id]


def city_cache_path(city: str) -> str:
    return project_path('data', CITIES[city]['cache'])


def nearest_node(G: nx.MultiDiGraph, lat: float, lon: float):
    k = np.cos(np.radians(lat))
    return min(G.nodes, key=lambda n: (G.nodes[n]['y'] - lat) ** 2 + ((G.nodes[n]['x'] - lon) * k) ** 2)


def _with_retry(fn, what: str, on_retry=None):
    """The public Overpass/Nominatim servers are often busy: retry with backoff."""
    import time
    for attempt in range(4):
        try:
            return fn()
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"Could not download {what} ({e.__class__.__name__}: {str(e)[:200]})") from e
            wait = 20 * (attempt + 1)
            print(f"  download failed ({e.__class__.__name__}), retrying in {wait} s...", flush=True)
            if on_retry:
                on_retry(attempt + 2, wait)
            time.sleep(wait)


def _download_area_graph(area: Dict, on_retry=None) -> nx.MultiDiGraph:
    if area['kind'] == 'point':
        lat, lon = area['center']
        return _with_retry(lambda: ox.graph_from_point((lat, lon), dist=area['radius_m'], network_type='drive'),
                           area['label'], on_retry)
    return _with_retry(lambda: ox.graph_from_place(area['place'], network_type='drive'), area['label'], on_retry)


def load_city_graph(city: str = 'tunis', cache_path: str = None, force_download: bool = False) -> nx.MultiDiGraph:
    """Load (or download once) the road network of an area."""
    area = CITIES[city]
    cache_path = cache_path or city_cache_path(city)
    if not force_download and os.path.exists(cache_path):
        return load_graph(cache_path)
    print(f"Downloading {area['label']} road network from OpenStreetMap...")
    G = _download_area_graph(area)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(G, f)
    return G


def _slug(text: str) -> str:
    import re
    import unicodedata
    t = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()
    t = re.sub(r'[^a-z0-9]+', '_', t).strip('_')
    return (t or 'zone')[:30]


ROAD_CLASSES = (('main', 'Grands axes', 0.8), ('secondary', 'Routes secondaires', 0.4), ('local', 'Rues locales', 0.0))


def road_class(highway) -> str:
    from env_routing import ROAD_LEVEL
    if isinstance(highway, list):
        highway = highway[0]
    level = ROAD_LEVEL.get(highway, 0.2)
    return next(key for key, _, lo in ROAD_CLASSES if level >= lo)


def network_stats(G: nx.MultiDiGraph) -> Dict:
    """Intersections, road segments and km of road by class (each two-way street counted once)."""
    seen, km = set(), {key: 0.0 for key, _, _ in ROAD_CLASSES}
    for u, v, d in G.edges(data=True):
        pair = (min(u, v), max(u, v))
        if pair in seen:
            continue
        seen.add(pair)
        km[road_class(d.get('highway'))] += d.get('length', 0.0) / 1000.0
    return {'nodes': G.number_of_nodes(), 'segments': len(seen), 'km_total': round(sum(km.values()), 1),
            'km_by_class': {k: round(v, 1) for k, v in km.items()}}


def add_area(kind: str, name: str = None, lat: float = None, lon: float = None,
             radius_m: float = DEFAULT_POINT_RADIUS, label: str = None, progress=None) -> Dict:
    """
    Download a new area and register it.

    kind='place': an OSM place name, e.g. "La Marsa, Tunisia" (refused above MAX_AREA_KM2;
                  places OSM only knows as a point fall back to a circle of DEFAULT_POINT_RADIUS).
    kind='point': a circle of radius_m metres around (lat, lon).
    progress(stage, text): optional callback, stages 'geocode', 'download', 'stats', 'save'.
    """
    step = progress or (lambda stage, text: None)
    if kind == 'place':
        step('geocode', f'Recherche de « {name} » sur OpenStreetMap')
        if not name or not name.strip():
            raise ValueError('nom de lieu vide')
        name = name.strip()
        gdf = _with_retry(lambda: ox.geocode_to_gdf(name), name,
                          lambda n, wait: step('geocode', f'Serveur OpenStreetMap occupé : essai {n}/4 dans {wait} s'))
        geom = gdf.geometry.iloc[0]
        if geom.geom_type in ('Polygon', 'MultiPolygon'):
            km2 = float(gdf.to_crs(gdf.estimate_utm_crs()).area.iloc[0]) / 1e6
            if km2 > MAX_AREA_KM2:
                raise ValueError(f'« {name} » couvre {km2:.0f} km², trop grand (max {MAX_AREA_KM2} km²). '
                                 f'Choisissez une ville plus petite ou une zone sur la carte.')
            c = geom.centroid
            area = {'label': label or name.split(',')[0].strip(), 'kind': 'place', 'place': name,
                    'center': (c.y, c.x), 'km2': round(km2, 1)}
        else:  # OSM only has a point for this place: take a circle around it
            c = geom.centroid
            area = {'label': label or name.split(',')[0].strip(), 'kind': 'point', 'place': name,
                    'center': (c.y, c.x), 'radius_m': DEFAULT_POINT_RADIUS}
    elif kind == 'point':
        radius_m = float(radius_m)
        if not (300 <= radius_m <= 10000):
            raise ValueError('rayon entre 300 m et 10 km')
        area = {'label': label or f'Zone {lat:.3f}, {lon:.3f} ({radius_m / 1000:.1f} km)', 'kind': 'point',
                'center': (float(lat), float(lon)), 'radius_m': radius_m}
    else:
        raise ValueError(f'unknown area kind {kind}')

    user = _load_user_areas()
    base = _slug(area['label'])
    area_id, i = base, 2
    while area_id in BUILTIN_AREAS or area_id in user:
        area_id, i = f'{base}_{i}', i + 1
    area['cache'] = f'areas/{area_id}.pkl'

    step('download', 'Téléchargement des routes et construction du réseau')
    G = _download_area_graph(area, lambda n, wait: step(
        'download', f'Serveur OpenStreetMap occupé : essai {n}/4 dans {wait} s'))
    step('stats', 'Analyse du réseau')
    if len(G) < 30:
        raise ValueError(f'trop peu de routes dans « {area["label"]} » ({len(G)} intersections)')
    lats = [d['y'] for _, d in G.nodes(data=True)]
    lons = [d['x'] for _, d in G.nodes(data=True)]
    area.update(nodes=len(G), bbox=[min(lats), min(lons), max(lats), max(lons)], stats=network_stats(G))
    step('save', 'Enregistrement')
    path = project_path('data', area['cache'])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(G, f)
    user[area_id] = area
    _save_user_areas(user)
    return dict(area, id=area_id)


def delete_area(area_id: str):
    if area_id in BUILTIN_AREAS:
        raise ValueError('la zone intégrée ne peut pas être supprimée')
    user = _load_user_areas()
    if area_id not in user:
        raise ValueError('zone introuvable')
    path = project_path('data', user[area_id]['cache'])
    if os.path.exists(path):
        os.remove(path)
    del user[area_id]
    _save_user_areas(user)


def load_graph(cache_path: str = None, force_download: bool = False, place: str = None) -> nx.MultiDiGraph:
    """Load a cached road network (downloads go through load_city_graph)."""
    if cache_path is None:
        cache_path = city_cache_path('tunis')
    if force_download or not os.path.exists(cache_path):
        return load_city_graph('tunis', cache_path, force_download=True)
    print(f"Loading cached graph from {cache_path}...")
    with open(cache_path, 'rb') as f:
        G = pickle.load(f)
    print(f"Loaded graph with {len(G.nodes)} nodes and {len(G.edges)} edges")
    return G


def preprocess_graph(G: nx.MultiDiGraph, 
                     distance_weight: float = 0.4,
                     time_weight: float = 0.4,
                     quality_weight: float = 0.2) -> nx.MultiDiGraph:
    """
    Preprocess the graph by adding computed cost attributes to edges.
    
    Cost combines:
    - Distance (length in meters)
    - Time (estimated from distance and speed)
    - Road quality (based on highway type)
    
    Args:
        G: Input graph
        distance_weight: Weight for distance component (0-1)
        time_weight: Weight for time component (0-1)
        quality_weight: Weight for quality component (0-1)
        
    Returns:
        Preprocessed graph with cost attributes
    """
    print("Preprocessing graph...")
    
    # Normalize weights
    total_weight = distance_weight + time_weight + quality_weight
    distance_weight /= total_weight
    time_weight /= total_weight
    quality_weight /= total_weight
    
    # Store normalization factors for later use
    max_distance = 0
    max_time = 0
    
    # First pass: compute raw values and find max for normalization
    for u, v, key, data in G.edges(keys=True, data=True):
        # Get length (distance in meters)
        length = data.get('length', 100)  # Default 100m if missing
        
        # Get or estimate speed
        highway_type = data.get('highway', 'unclassified')
        if isinstance(highway_type, list):
            highway_type = highway_type[0]
        
        # Try to get maxspeed from OSM data
        maxspeed = data.get('maxspeed', None)
        if maxspeed:
            try:
                if isinstance(maxspeed, list):
                    maxspeed = maxspeed[0]
                # Handle different formats (e.g., "50", "50 km/h", "30 mph")
                if isinstance(maxspeed, str):
                    maxspeed = maxspeed.replace(' km/h', '').replace(' mph', '')
                    if 'mph' in str(data.get('maxspeed', '')):
                        speed_kmh = float(maxspeed) * 1.60934  # Convert mph to km/h
                    else:
                        speed_kmh = float(maxspeed)
                else:
                    speed_kmh = float(maxspeed)
            except (ValueError, TypeError):
                speed_kmh = DEFAULT_SPEEDS.get(highway_type, 40)
        else:
            speed_kmh = DEFAULT_SPEEDS.get(highway_type, 40)
        
        # Calculate time in seconds
        time_seconds = (length / 1000) / speed_kmh * 3600  # Convert to hours then to seconds
        
        # Get road quality
        quality = ROAD_QUALITY.get(highway_type, 0.5)
        
        # Store raw values
        data['distance'] = length
        data['time'] = time_seconds
        data['speed'] = speed_kmh
        data['quality'] = quality
        data['highway_type'] = highway_type
        
        # Track max values
        max_distance = max(max_distance, length)
        max_time = max(max_time, time_seconds)
    
    # Second pass: compute normalized composite cost
    for u, v, key, data in G.edges(keys=True, data=True):
        # Normalize components to [0, 1]
        norm_distance = data['distance'] / max_distance if max_distance > 0 else 0
        norm_time = data['time'] / max_time if max_time > 0 else 0
        norm_quality = 1 - data['quality']  # Invert so lower quality = higher cost
        
        # Composite cost (lower is better)
        cost = (distance_weight * norm_distance + 
                time_weight * norm_time + 
                quality_weight * norm_quality)
        
        data['cost'] = cost
        
        # Also store the actual distance/time for metrics
        data['weight'] = cost  # NetworkX uses 'weight' for shortest path algorithms
    
    print(f"Preprocessed {len(G.edges)} edges with cost attributes")
    print(f"Cost weights: distance={distance_weight:.2f}, time={time_weight:.2f}, quality={quality_weight:.2f}")
    
    return G


def get_random_node_pairs(G: nx.MultiDiGraph, 
                          n_pairs: int = 100,
                          min_distance: float = 1000,
                          max_distance: float = 10000,
                          seed: int = 42) -> List[Tuple[int, int]]:
    """
    Generate random start-goal node pairs for training/testing.
    
    Args:
        G: Road network graph
        n_pairs: Number of pairs to generate
        min_distance: Minimum straight-line distance between nodes (meters)
        max_distance: Maximum straight-line distance between nodes (meters)
        seed: Random seed for reproducibility
        
    Returns:
        List of (start_node, goal_node) tuples
    """
    np.random.seed(seed)
    nodes = list(G.nodes())
    pairs = []
    seen = set()
    
    print(f"Generating {n_pairs} random node pairs...")
    
    attempts = 0
    max_attempts = n_pairs * 100
    
    while len(pairs) < n_pairs and attempts < max_attempts:
        attempts += 1
        
        # Sample two random nodes
        start, goal = np.random.choice(nodes, size=2, replace=False)
        
        # Check if there's a path between them
        if not nx.has_path(G, start, goal):
            continue
        
        # Calculate straight-line distance
        start_pos = (G.nodes[start]['y'], G.nodes[start]['x'])
        goal_pos = (G.nodes[goal]['y'], G.nodes[goal]['x'])
        
        # Haversine distance calculation
        from math import radians, cos, sin, asin, sqrt
        lat1, lon1 = radians(start_pos[0]), radians(start_pos[1])
        lat2, lon2 = radians(goal_pos[0]), radians(goal_pos[1])
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        distance = 6371000 * c  # Earth radius in meters
        
        # Check distance constraints
        if min_distance <= distance <= max_distance and (start, goal) not in seen:
            seen.add((start, goal))  # no duplicates -> no train/test leakage
            pairs.append((start, goal))
    
    if len(pairs) < n_pairs:
        print(f"Warning: Only generated {len(pairs)} pairs (requested {n_pairs})")
    else:
        print(f"Generated {len(pairs)} valid node pairs")
    
    return pairs


def create_small_graph(G: nx.MultiDiGraph, 
                       n_nodes: int = 500,
                       center_node: int = None,
                       seed: int = 42,
                       center_latlon: Tuple[float, float] = None) -> nx.MultiDiGraph:
    """
    Create a smaller connected subgraph using BFS expansion.
    
    This ensures the subgraph stays connected by growing outward from
    a starting node using breadth-first search.
    
    Args:
        G: Full road network graph
        n_nodes: Target number of nodes in the subgraph
        center_node: Optional starting node (random if None)
        seed: Random seed for reproducibility
        
    Returns:
        Smaller connected subgraph
    """
    np.random.seed(seed)
    
    print(f"Creating subgraph with ~{n_nodes} nodes...")
    
    # Get the largest weakly connected component first
    largest_cc = max(nx.weakly_connected_components(G), key=len)
    G_connected = G.subgraph(largest_cc)
    
    print(f"Largest connected component has {len(G_connected.nodes)} nodes")
    
    # If requesting more nodes than available, use all
    if n_nodes >= len(G_connected.nodes):
        largest_scc = max(nx.strongly_connected_components(G_connected), key=len)
        print(f"Using entire map: largest strongly connected component ({len(largest_scc)} nodes)")
        return G.subgraph(largest_scc).copy()
    
    # Grow from a given location (e.g. a city centre), else from a random node
    if center_latlon is not None:
        center_node = nearest_node(G_connected, *center_latlon)
    if center_node is None or center_node not in G_connected:
        center_node = np.random.choice(list(G_connected.nodes()))
    
    # BFS expansion to maintain connectivity
    subgraph_nodes = set([center_node])
    frontier = set([center_node])
    
    while len(subgraph_nodes) < n_nodes and frontier:
        # Get all neighbors of current frontier
        new_frontier = set()
        for node in frontier:
            # Add neighbors (both incoming and outgoing for directed graph)
            for neighbor in G_connected.successors(node):
                if neighbor not in subgraph_nodes:
                    new_frontier.add(neighbor)
            for neighbor in G_connected.predecessors(node):
                if neighbor not in subgraph_nodes:
                    new_frontier.add(neighbor)
        
        # If we would exceed target, sample from new frontier
        if len(subgraph_nodes) + len(new_frontier) > n_nodes:
            remaining = n_nodes - len(subgraph_nodes)
            new_frontier = set(np.random.choice(list(new_frontier), 
                                               size=remaining, 
                                               replace=False))
        
        # Add new frontier to subgraph
        subgraph_nodes.update(new_frontier)
        frontier = new_frontier
    
    # Create the subgraph
    subgraph = G.subgraph(subgraph_nodes).copy()

    # Keep only the largest strongly connected component so every node can
    # reach every other node (no one-way dead ends that trap the agent).
    largest_scc = max(nx.strongly_connected_components(subgraph), key=len)
    if len(largest_scc) < len(subgraph):
        print(f"Keeping largest strongly connected component: "
              f"{len(largest_scc)}/{len(subgraph)} nodes")
        subgraph = subgraph.subgraph(largest_scc).copy()
    
    print(f"Created subgraph with {len(subgraph.nodes)} nodes and {len(subgraph.edges)} edges")
    
    return subgraph


def build_graph_from_config(cfg: Dict) -> nx.MultiDiGraph:
    """
    Build the exact graph a training run used, from its config (train_config.json or the
    train.py arguments). Single place for this, so training, evaluation, the comparison
    script and the live page always agree.
    """
    city = cfg.get('city') or 'tunis'
    cache = cfg.get('graph_cache')
    if not cache or not os.path.exists(cache):
        cache = city_cache_path(city)
    print(f"Loading {CITIES[city]['label']} road network...")
    G = load_city_graph(city, cache)
    if cfg.get('use_small_graph', True):
        G = create_small_graph(G, n_nodes=cfg['small_graph_nodes'], seed=cfg['seed'],
                               center_latlon=tuple(CITIES[city]['center']))
    return preprocess_graph(G, distance_weight=cfg['distance_weight'],
                            time_weight=cfg['time_weight'], quality_weight=cfg['quality_weight'])


def split_train_test(pairs: List[Tuple[int, int]], 
                     test_ratio: float = 0.2,
                     seed: int = 42) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Split node pairs into training and testing sets.
    
    Args:
        pairs: List of (start, goal) node pairs
        test_ratio: Ratio of pairs to use for testing
        seed: Random seed
        
    Returns:
        (train_pairs, test_pairs)
    """
    np.random.seed(seed)
    n_test = int(len(pairs) * test_ratio)
    
    # Shuffle pairs
    shuffled = pairs.copy()
    np.random.shuffle(shuffled)
    
    test_pairs = shuffled[:n_test]
    train_pairs = shuffled[n_test:]
    
    print(f"Split: {len(train_pairs)} training pairs, {len(test_pairs)} test pairs")
    
    return train_pairs, test_pairs


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")
    
    # Load graph
    G = load_city_graph()
    
    # Preprocess
    G = preprocess_graph(G)
    
    # Generate pairs
    pairs = get_random_node_pairs(G, n_pairs=50)
    train_pairs, test_pairs = split_train_test(pairs)
    
    print("\nData loader test complete!")
    print(f"Graph: {len(G.nodes)} nodes, {len(G.edges)} edges")
    print(f"Pairs: {len(train_pairs)} train, {len(test_pairs)} test")
