"""
Routing Environment for Reinforcement Learning

This module implements the RL environment for route optimization.
The agent navigates through the Tunis road network to find optimal paths.
"""

import networkx as nx
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from math import radians, cos, sin, asin, sqrt

# Road hierarchy level seen by the agent with the 'roadtype' view (1 = main road)
ROAD_LEVEL = {
    'motorway': 1.0, 'motorway_link': 0.9, 'trunk': 1.0, 'trunk_link': 0.9,
    'primary': 0.8, 'primary_link': 0.7, 'secondary': 0.6, 'secondary_link': 0.5,
    'tertiary': 0.4, 'tertiary_link': 0.35, 'unclassified': 0.25, 'residential': 0.2,
    'living_street': 0.1, 'service': 0.1,
}
REF_SPEED_MS = 50 / 3.6  # converts seconds into "metres at 50 km/h" for the time objective
OBJECTIVES = ('distance', 'time')

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    """
    # Convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

    # Haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371000 # Radius of earth in meters
    return c * r


class RoutingEnv:
    """
    Reinforcement Learning environment for route optimization.
    
    State: (current_node, goal_node, distance_to_goal, current_road_features)
    Actions: Available neighbor nodes
    Reward: Negative cost with penalties for loops and bonuses for progress
    """ 
    
    def __init__(self, graph: nx.MultiDiGraph, max_steps: int = 500, features: List[str] = None,
                 no_uturn: bool = False, objective: str = None):
        """
        Initialize the routing environment.
        
        Args:
            graph: Road network graph with cost attributes
            max_steps: Maximum steps per episode before termination
            features: Optional extra feature groups the agent sees, any of
                      'direction', 'lookahead', 'visits' (see OPTIONAL_FEATURES)
            no_uturn: if True, the agent cannot go straight back to the node it just
                      came from, except at a dead end (cuts back-and-forth moves)
        """
        self.no_uturn = bool(no_uturn)
        # objective=None keeps the original reward (models trained before objectives existed)
        if objective is not None and objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        self.objective = objective
        self.graph = graph
        self.max_steps = max_steps
        self.features = self.normalize_features(features)
        self.n_features = self.feature_dim(self.features)
        self.visit_counts = {}
        
        # Create node to index mapping for state representation
        self.nodes = list(graph.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        self.n_nodes = len(self.nodes)
        
        # Episode state
        self.current_node = None
        self.goal_node = None
        self.start_node = None
        self.visited_nodes = set()
        self.path = []
        self.total_cost = 0.0
        self.steps = 0
        
        self.node_positions = {
            node: (data['y'], data['x']) 
            for node, data in graph.nodes(data=True)
        }
        
        # Precompute bounds for normalization
        lats = [pos[0] for pos in self.node_positions.values()]
        lons = [pos[1] for pos in self.node_positions.values()]
        self.min_lat, self.max_lat = min(lats), max(lats)
        self.min_lon, self.max_lon = min(lons), max(lons)
        self.lat_range = max(1e-6, self.max_lat - self.min_lat)
        self.lon_range = max(1e-6, self.max_lon - self.min_lon)
        # Max distance = diagonal of the map's bounding box (scales with graph size)
        self.max_dist = max(1.0, haversine_distance(
            self.min_lon, self.min_lat, self.max_lon, self.max_lat))
        
    def reset(self, start: int, goal: int) -> Dict[str, Any]:
        """
        Reset the environment for a new episode.
        
        Args:
            start: Starting node ID
            goal: Goal node ID
            
        Returns:
            Initial state dictionary
        """
        self.current_node = start
        self.goal_node = goal
        self.start_node = start
        self.visited_nodes = {start}
        self.visit_counts = {start: 1}
        self.path = [start]
        self.total_cost = 0.0
        self.steps = 0
        
        return self.get_state()
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get the current state representation.
        
        Returns:
            Dictionary containing:
                - current_node: Current node ID
                - goal_node: Goal node ID
                - current_idx: Index of current node
                - goal_idx: Index of goal node
                - distance_to_goal: Straight-line distance to goal
                - steps: Number of steps taken
                - visited_count: Number of unique nodes visited
        """
        # Calculate straight-line distance to goal
        current_pos = self.node_positions[self.current_node]
        goal_pos = self.node_positions[self.goal_node]
        
        # Calculate Haversine distance (meters)
        # node_positions are (lat, lon); haversine_distance takes (lon, lat, lon, lat)
        distance_to_goal = haversine_distance(
            current_pos[1], current_pos[0],
            goal_pos[1], goal_pos[0]
        )
        
        state = {
            'current_node': self.current_node,
            'goal_node': self.goal_node,
            'current_idx': self.node_to_idx[self.current_node],
            'goal_idx': self.node_to_idx[self.goal_node],
            'distance_to_goal': distance_to_goal,
            'steps': self.steps,
            'visited_count': len(self.visited_nodes),
            # Normalize inputs to [0, 1] range
            'norm_dist': distance_to_goal / self.max_dist,
            'norm_current_lat': (current_pos[0] - self.min_lat) / self.lat_range,
            'norm_current_lon': (current_pos[1] - self.min_lon) / self.lon_range,
            'norm_goal_lat': (goal_pos[0] - self.min_lat) / self.lat_range,
            'norm_goal_lon': (goal_pos[1] - self.min_lon) / self.lon_range,
        }
        # Candidate moves and their features (used by the DQN agent)
        state['actions'] = self.get_available_actions()
        state['action_features'] = self.get_action_features(state['actions'])
        return state
    
    # Number of features describing each candidate road (see get_action_features)
    N_ACTION_FEATURES = 8  # base features, always present

    # Optional feature groups (name -> number of features), in canonical order
    OPTIONAL_FEATURES = {
        'direction': 2,   # cos / sin of the angle between the road and the direction of the goal
        'lookahead': 3,   # beyond the next intersection: dead end?, exits, best next progress
        'visits': 1,      # how many times the next node was already visited (loops)
        'roadtype': 2,    # road hierarchy level (1 = main road) and speed limit of the road
    }

    @classmethod
    def normalize_features(cls, features) -> List[str]:
        if isinstance(features, str):
            features = [f for f in features.split(',') if f.strip()]
        features = [f.strip() for f in (features or [])]
        unknown = set(features) - set(cls.OPTIONAL_FEATURES)
        if unknown:
            raise ValueError(f"unknown features {sorted(unknown)}; choose from {list(cls.OPTIONAL_FEATURES)}")
        return [f for f in cls.OPTIONAL_FEATURES if f in features]

    @classmethod
    def feature_dim(cls, features) -> int:
        return cls.N_ACTION_FEATURES + sum(cls.OPTIONAL_FEATURES[f] for f in cls.normalize_features(features))

    def _best_edge(self, u, v) -> Dict:
        """Attributes of the cheapest parallel edge u -> v (the one routes are measured on)."""
        return min(self.graph[u][v].values(), key=lambda e: e.get('cost', 1.0))

    def edge_cost_m(self, u, v) -> float:
        """Real cost of a road in metres: its length, or its travel time in metres at 50 km/h."""
        e = self._best_edge(u, v)
        if self.objective == 'time':
            return e.get('time', 0.0) * REF_SPEED_MS
        return e.get('distance', e.get('length', 0.0))

    def _min_length(self, u, v) -> float:
        return min(self.graph[u][v][k].get('length', 100.0) for k in self.graph[u][v])

    def _extra_features(self, node, d_next) -> List[float]:
        """Optional features for the move current_node -> node (same order as OPTIONAL_FEATURES)."""
        out = []
        cur = self.current_node
        if 'direction' in self.features:
            (lat0, lon0), (lat1, lon1) = self.node_positions[cur], self.node_positions[node]
            latg, long_ = self.node_positions[self.goal_node]
            k = cos(radians(lat0))  # local flat projection
            rx, ry = (lon1 - lon0) * k, lat1 - lat0
            gx, gy = (long_ - lon0) * k, latg - lat0
            norm = sqrt(rx * rx + ry * ry) * sqrt(gx * gx + gy * gy)
            if norm > 0:
                out += [(rx * gx + ry * gy) / norm, (gx * ry - gy * rx) / norm]  # cos, sin (left > 0)
            else:
                out += [0.0, 0.0]
        if 'lookahead' in self.features:
            nexts = [s for s in self.graph.successors(node) if s != node and s != cur]
            best = max(((d_next - self._dist_to_goal(s)) / max(1.0, self._min_length(node, s))
                        for s in nexts), default=-1.0)
            out += [1.0 if not nexts else 0.0, min(len(nexts), 5) / 5.0, best]
        if 'visits' in self.features:
            out.append(min(self.visit_counts.get(node, 0), 5) / 5.0)
        if 'roadtype' in self.features:
            e = self._best_edge(cur, node)
            out += [ROAD_LEVEL.get(e.get('highway_type'), 0.2), min(e.get('speed', 40.0), 130.0) / 100.0]
        return out

    def _dist_to_goal(self, node) -> float:
        pos, goal_pos = self.node_positions[node], self.node_positions[self.goal_node]
        return haversine_distance(pos[1], pos[0], goal_pos[1], goal_pos[0])

    def get_action_features(self, actions: List[int]) -> np.ndarray:
        """
        Describe each candidate move (outgoing road) with features that mean the
        same thing at every intersection, so one network generalizes across the map.

        Returns array of shape (len(actions), n_features).
        """
        cur_dist = self._dist_to_goal(self.current_node)
        feats = np.zeros((len(actions), self.n_features), dtype=np.float32)
        for i, a in enumerate(actions):
            node = self.nodes[a]
            if node == self.current_node:  # "stay" fallback when no neighbors
                continue
            d_next = self._dist_to_goal(node)
            edge_len = max(1.0, min(self.graph[self.current_node][node][k].get('length', 100.0)
                                    for k in self.graph[self.current_node][node]))
            feats[i] = [
                (cur_dist - d_next) / edge_len,          # progress per metre, in [-1, 1]
                d_next / self.max_dist,                  # remaining distance after move
                cur_dist / self.max_dist,                # current distance
                min(edge_len / 500.0, 2.0),              # road length
                self._get_edge_cost(self.current_node, node),
                1.0 if node in self.visited_nodes else 0.0,
                1.0 if node == self.goal_node else 0.0,
                self.steps / self.max_steps,
            ] + self._extra_features(node, d_next)
        return feats

    def get_available_actions(self) -> List[int]:
        """
        Get list of available actions (neighbor node indices) from current state.
        
        Returns:
            List of neighbor node indices (not IDs)
        """
        # Get all outgoing edges from current node
        neighbors = []
        for neighbor in self.graph.successors(self.current_node):
            # Convert node ID to index (successors() is already de-duplicated)
            if neighbor != self.current_node:
                neighbors.append(self.node_to_idx[neighbor])
        if self.no_uturn and len(self.path) >= 2:
            came_from = self.node_to_idx[self.path[-2]]
            forward = [n for n in neighbors if n != came_from]
            if forward:  # keep the U-turn only when it is the only way out (dead end)
                neighbors = forward
        
        return neighbors if neighbors else [self.node_to_idx[self.current_node]]  # Stay in place if no neighbors
    
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute an action (move to a neighbor node).
        
        Args:
            action: Next node INDEX to move to (not node ID)
            
        Returns:
            (next_state, reward, done, info)
        """
        self.steps += 1
        
        # Check if action is valid
        available_actions = self.get_available_actions()
        if action not in available_actions:
            # Invalid action - stay in place with penalty
            return self.get_state(), -10.0, False, {'invalid_action': True}
        
        # Convert action index to node ID
        action_node_id = self.nodes[action]
        
        # Calculate cost of this move
        edge_cost = self._get_edge_cost(self.current_node, action_node_id)
        cost_m = self.edge_cost_m(self.current_node, action_node_id) if self.objective else 0.0
        
        # Calculate previous distance to goal
        prev_distance = self._dist_to_goal(self.current_node)
        
        # Move to next node
        prev_node = self.current_node
        self.current_node = action_node_id
        self.path.append(action_node_id)
        self.total_cost += edge_cost
        
        # Calculate new distance to goal
        new_distance = self._dist_to_goal(self.current_node)
        
        # Calculate reward
        reward = self._calculate_reward(
            edge_cost=edge_cost,
            prev_distance=prev_distance,
            new_distance=new_distance,
            action=action_node_id,
            prev_node=prev_node,
            cost_m=cost_m,
        )
        
        # Check if goal reached
        done = (self.current_node == self.goal_node)
        
        # Check if max steps exceeded
        if self.steps >= self.max_steps:
            done = True
            reward -= 10.0  # Penalty for timeout
        
        # Track visited nodes
        self.visited_nodes.add(self.current_node)
        self.visit_counts[self.current_node] = self.visit_counts.get(self.current_node, 0) + 1
        
        # Info dictionary
        info = {
            'path_length': len(self.path),
            'total_cost': self.total_cost,
            'goal_reached': self.current_node == self.goal_node,
            'edge_cost': edge_cost,
        }
        
        return self.get_state(), reward, done, info
    
    def _get_edge_cost(self, u: int, v: int) -> float:
        """Get the cost of moving from node u to node v."""
        # Handle MultiDiGraph - there might be multiple edges
        if self.graph.has_edge(u, v):
            # Get the edge with minimum cost
            min_cost = float('inf')
            for key in self.graph[u][v]:
                cost = self.graph[u][v][key].get('cost', 1.0)
                min_cost = min(min_cost, cost)
            return min_cost
        return 1.0  # Default cost if edge doesn't exist
    
    def _calculate_reward(self, 
                         edge_cost: float,
                         prev_distance: float,
                         new_distance: float,
                         action: int,
                         prev_node: int,
                         cost_m: float = 0.0) -> float:
        """
        Reward on a scale that keeps Q-values in the ~[-100, 100] range.

        - Progress: +1 per 10 m closer to the goal (-1 per 10 m away)
        - Edge cost: small penalty so shorter/cheaper paths are preferred
        - Step penalty: discourages wandering
        - Revisit penalty: discourages loops
        - Goal: +100
        """
        progress = prev_distance - new_distance
        if self.objective:
            # Potential-based shaping: 0.1 * (progress - real cost of the road). Summed over a
            # trip this is 0.1 * (start distance - total cost), so the best policy is exactly
            # the cheapest route (shortest, or fastest with objective='time').
            reward = 0.1 * (progress - cost_m)
        else:
            # Original reward (kept for older models): mostly rewards getting closer
            reward = progress * 0.1
            reward -= edge_cost
        reward -= 0.1

        # Revisit penalty grows with each extra pass: -1, -2, ... up to -5
        if action in self.visited_nodes and action != self.goal_node:
            reward -= min(self.visit_counts.get(action, 1), 5)

        if action == self.goal_node:
            reward += 100.0

        return reward
    
    def get_path_metrics(self) -> Dict[str, float]:
        """
        Calculate metrics for the current path.
        
        Returns:
            Dictionary with distance, time, and cost metrics
        """
        total_distance = 0.0
        total_time = 0.0
        total_cost = 0.0
        
        for i in range(len(self.path) - 1):
            u, v = self.path[i], self.path[i + 1]
            
            if self.graph.has_edge(u, v):
                # Get edge with minimum cost
                min_cost = float('inf')
                best_edge = None
                
                for key in self.graph[u][v]:
                    cost = self.graph[u][v][key].get('cost', 1.0)
                    if cost < min_cost:
                        min_cost = cost
                        best_edge = self.graph[u][v][key]
                
                if best_edge:
                    total_distance += best_edge.get('distance', 0)
                    total_time += best_edge.get('time', 0)
                    total_cost += best_edge.get('cost', 0)
        
        return {
            'distance_m': total_distance,
            'time_s': total_time,
            'time_min': total_time / 60.0,
            'cost': total_cost,
            'num_nodes': len(self.path),
        }


if __name__ == "__main__":
    # Test the environment
    print("Testing routing environment...")
    
    from data_loader import load_city_graph, preprocess_graph
    
    # Load and preprocess graph
    G = load_city_graph()
    G = preprocess_graph(G)
    
    # Create environment
    env = RoutingEnv(G)
    
    # Get two random connected nodes
    nodes = list(G.nodes())
    start, goal = nodes[0], nodes[100]
    
    # Reset environment
    state = env.reset(start, goal)
    print(f"\nStarting episode: {start} -> {goal}")
    print(f"Initial state: {state}")
    
    # Take a few random steps
    for i in range(5):
        actions = env.get_available_actions()
        action = np.random.choice(actions)
        
        next_state, reward, done, info = env.step(action)
        print(f"\nStep {i+1}:")
        print(f"  Action: {action}")
        print(f"  Reward: {reward:.2f}")
        print(f"  Done: {done}")
        print(f"  Info: {info}")
        
        if done:
            break
    
    print("\nEnvironment test complete!")
