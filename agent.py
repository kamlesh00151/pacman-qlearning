"""
agent.py - Q-Learning Agent (tabular)
"""
import numpy as np
import pickle
import os

class QLearningAgent:
    def __init__(
        self,
        num_actions=4,
        lr=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        self.num_actions   = num_actions
        self.lr            = lr
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table       = {}

    def _get_q(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.num_actions)
        return self.q_table[state]

    def select_action(self, state, training=True):
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        return int(np.argmax(self._get_q(state)))

    def update(self, state, action, reward, next_state, done):
        q      = self._get_q(state)
        q_next = self._get_q(next_state)
        target = reward + (0 if done else self.gamma * np.max(q_next))
        q[action] += self.lr * (target - q[action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path="models/q_table.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "q_table": self.q_table,
                "epsilon": self.epsilon,
            }, f)

    def load(self, path="models/q_table.pkl"):
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
        return True
