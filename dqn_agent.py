import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        self.capacity = capacity
        self.state_dim = state_dim
        self._ptr = 0
        self._size = 0
        self._write_epoch = 0

        self._states = np.zeros((capacity, state_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._epoch_flags = np.zeros(capacity, dtype=np.int64)

    def push(self, state, action, reward, next_state, done):
        idx = self._ptr
        self._states[idx] = state
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_states[idx] = next_state
        self._dones[idx] = done
        self._epoch_flags[idx] = self._write_epoch
        self._ptr = (self._ptr + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1
        self._write_epoch += 1

    def sample(self, batch_size: int):
        current_size = self._size
        if current_size < batch_size:
            return None

        unsafe_idx = self._ptr if self._size >= self.capacity else -1

        if self._size >= self.capacity:
            valid_indices = np.delete(np.arange(self.capacity), unsafe_idx)
        else:
            valid_indices = np.arange(current_size)

        chosen_positions = np.random.choice(len(valid_indices), size=batch_size, replace=False)
        indices = valid_indices[chosen_positions]

        epoch_snapshot = self._epoch_flags[indices].copy()

        states = self._states[indices].copy()
        actions = self._actions[indices].copy()
        rewards = self._rewards[indices].copy()
        next_states = self._next_states[indices].copy()
        dones = self._dones[indices].copy()

        current_epochs = self._epoch_flags[indices]
        if not np.array_equal(epoch_snapshot, current_epochs):
            dirty_mask = epoch_snapshot != current_epochs
            n_dirty = int(dirty_mask.sum())
            if n_dirty > 0:
                clean = np.where(~dirty_mask)[0]
                if len(clean) < batch_size:
                    return None
                selected = np.random.choice(clean, size=batch_size, replace=False)
                states = self._states[indices[selected]].copy()
                actions = self._actions[indices[selected]].copy()
                rewards = self._rewards[indices[selected]].copy()
                next_states = self._next_states[indices[selected]].copy()
                dones = self._dones[indices[selected]].copy()

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return self._size


class DQNNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 64]
        layers = []
        prev_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 50000,
        batch_size: int = 64,
        target_update_freq: int = 200,
        hidden_dims=None,
        device: str = "auto",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.policy_net = DQNNetwork(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(buffer_capacity, state_dim)
        self.train_step_count = 0
        self._nan_strike_count = 0
        self._last_healthy_state = None

    def select_action(self, state: np.ndarray) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q = self.policy_net(s)
            return q.argmax(dim=1).item()

    def select_greedy_action(self, state: np.ndarray) -> int:
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q = self.policy_net(s)
            return q.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def _save_healthy_weights(self):
        self._last_healthy_state = {
            k: v.clone().detach() for k, v in self.policy_net.state_dict().items()
        }

    def _restore_healthy_weights(self):
        if self._last_healthy_state is not None:
            self.policy_net.load_state_dict(self._last_healthy_state)

    def _check_tensor_health(self, tensor: torch.Tensor, name: str) -> bool:
        if torch.isnan(tensor).any():
            return False
        if torch.isinf(tensor).any():
            return False
        return True

    def train_step(self) -> float:
        if len(self.buffer) < self.batch_size:
            return 0.0

        sample_result = self.buffer.sample(self.batch_size)
        if sample_result is None:
            return 0.0

        states, actions, rewards, next_states, dones = sample_result

        if (np.isnan(states).any() or np.isnan(next_states).any()
                or np.isnan(rewards).any() or np.isinf(states).any()
                or np.isinf(next_states).any() or np.isinf(rewards).any()):
            self._nan_strike_count += 1
            return 0.0

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        r = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        if not (self._check_tensor_health(s, "states")
                and self._check_tensor_health(ns, "next_states")
                and self._check_tensor_health(r, "rewards")):
            self._nan_strike_count += 1
            return 0.0

        q_values = self.policy_net(s).gather(1, a)

        if not self._check_tensor_health(q_values, "q_values"):
            self._nan_strike_count += 1
            self._restore_healthy_weights()
            return 0.0

        with torch.no_grad():
            next_q_max = self.target_net(ns).max(dim=1, keepdim=True)[0]
            target_q = r + self.gamma * next_q_max * (1.0 - d)

        if not self._check_tensor_health(target_q, "target_q"):
            self._nan_strike_count += 1
            self._restore_healthy_weights()
            return 0.0

        loss = self.criterion(q_values, target_q)

        self._save_healthy_weights()

        self.optimizer.zero_grad()
        loss.backward()

        has_nan_grad = False
        for p in self.policy_net.parameters():
            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                has_nan_grad = True
                break

        if has_nan_grad:
            self._nan_strike_count += 1
            self._restore_healthy_weights()
            return 0.0

        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.train_step_count += 1
        if self.train_step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "train_step_count": self.train_step_count,
                "nan_strike_count": self._nan_strike_count,
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(ckpt["policy_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt["epsilon"]
        self.train_step_count = ckpt["train_step_count"]
        self._nan_strike_count = ckpt.get("nan_strike_count", 0)
