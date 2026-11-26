"""
Deep Q-Learning Agent for Route Optimization

This module implements a DQN agent for learning routing policies.

ACTION DESIGN (why it works on any map size):
- The old design had one network output per node in the graph (5,000 outputs for a
  5,000-node map), even though only 2-4 of them are valid at any intersection. The
  network had to learn "go to node #317" separately for every node, so it could not
  generalize and got worse as the map grew.
- Now the network scores each *candidate road* from features that mean the same thing
  everywhere (progress toward the goal, remaining distance, road length, cost,
  visited?, is-goal?, time used). Q(s, a) = net(features(s, a)). One shared network
  works at every intersection, on any map size.
"""

import os
import random
from collections import deque, namedtuple
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Max outgoing roads per intersection we keep for batched targets (OSM rarely exceeds 8)
MAX_ACTIONS = 16

# Experience: features of the chosen action, reward, padded features of the next
# state's candidate actions + mask, done flag
Experience = namedtuple('Experience', ['action_feat', 'reward', 'next_feats', 'next_mask', 'done'])


class QNetwork(nn.Module):
    """Scores one (state, action) feature vector -> scalar Q-value."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


class ReplayBuffer:
    """Experience replay buffer for stable training."""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Experience(*args))

    def sample(self, batch_size: int) -> List[Experience]:
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Double DQN agent over per-road features.

    Uses experience replay, a target network, Huber loss and epsilon-greedy exploration.
    `n_nodes` is kept for API compatibility; the network size no longer depends on it.
    """

    def __init__(self,
                 n_nodes: int,
                 state_dim: int = 8,
                 hidden_dim: int = 128,
                 learning_rate: float = 0.0005,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 50000,
                 batch_size: int = 64,
                 target_update_freq: int = 10,
                 device: str = None,
                 features: List[str] = None,
                 no_uturn: bool = False,
                 objective: str = None):
        self.n_nodes = n_nodes
        self.state_dim = state_dim  # = number of features per candidate action
        self.hidden_dim = hidden_dim
        self.features = list(features or [])  # optional env feature groups this model was trained with
        self.no_uturn = bool(no_uturn)        # env rule this model was trained with
        self.objective = objective            # 'distance' / 'time' (None = original reward)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")

        self.q_network = QNetwork(state_dim, hidden_dim).to(self.device)
        self.target_network = QNetwork(state_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.SmoothL1Loss()  # Huber loss: robust to large TD errors
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        self.training_losses = []
        self.epsilon_history = []

    def _pad(self, feats: np.ndarray):
        """Pad a (k, F) feature array to (MAX_ACTIONS, F) plus a validity mask."""
        k = min(len(feats), MAX_ACTIONS)
        padded = np.zeros((MAX_ACTIONS, self.state_dim), dtype=np.float32)
        mask = np.zeros(MAX_ACTIONS, dtype=bool)
        padded[:k] = feats[:k]
        mask[:k] = True
        return padded, mask

    def select_action(self, state: Dict[str, Any], available_actions: List[int],
                      training: bool = True) -> int:
        """Epsilon-greedy over the state's candidate roads. Returns a node index."""
        actions = state['actions']
        if training and random.random() < self.epsilon:
            return random.choice(actions)
        with torch.no_grad():
            feats = torch.as_tensor(state['action_features'], device=self.device)
            q = self.q_network(feats)
        return actions[int(q.argmax().item())]

    def store_experience(self, state: Dict[str, Any], action: int, reward: float,
                         next_state: Dict[str, Any], done: bool, next_valid_actions: List[int] = None):
        """Store a transition. `action` is the node index that was chosen."""
        action_feat = state['action_features'][state['actions'].index(action)]
        next_feats, next_mask = self._pad(next_state['action_features'])
        self.replay_buffer.push(action_feat, reward, next_feats, next_mask, done)

    def train_step(self) -> float:
        """One gradient step on a replay batch (Double DQN target). Returns the loss."""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        batch = self.replay_buffer.sample(self.batch_size)
        action_feats = torch.as_tensor(np.stack([e.action_feat for e in batch]), device=self.device)
        rewards = torch.as_tensor([e.reward for e in batch], dtype=torch.float32, device=self.device)
        next_feats = torch.as_tensor(np.stack([e.next_feats for e in batch]), device=self.device)
        next_mask = torch.as_tensor(np.stack([e.next_mask for e in batch]), device=self.device)
        dones = torch.as_tensor([e.done for e in batch], dtype=torch.float32, device=self.device)

        current_q = self.q_network(action_feats)

        with torch.no_grad():
            # Double DQN: online net picks the next action, target net evaluates it
            online_next = self.q_network(next_feats).masked_fill(~next_mask, float('-inf'))
            best = online_next.argmax(dim=1, keepdim=True)
            target_next = self.target_network(next_feats).gather(1, best).squeeze(1)
            target_next = torch.where(next_mask.any(dim=1), target_next, torch.zeros_like(target_next))
            target_q = rewards + (1 - dones) * self.gamma * target_next

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)

    def save_model(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'n_nodes': self.n_nodes,
            'state_dim': self.state_dim,
            'hidden_dim': self.hidden_dim,
            'model_type': 'per_action_features',
            'features': self.features,
            'no_uturn': self.no_uturn,
            'objective': self.objective,
            'training_losses': self.training_losses,
            'epsilon_history': self.epsilon_history,
        }, path)
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get('model_type') != 'per_action_features':
            raise ValueError(f"{path} was trained with the old per-node model; retrain with src/train.py")
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.features = checkpoint.get('features', [])
        self.training_losses = checkpoint.get('training_losses', [])
        self.epsilon_history = checkpoint.get('epsilon_history', [])
        print(f"Model loaded from {path}")
        print(f"Current epsilon: {self.epsilon:.4f}")
