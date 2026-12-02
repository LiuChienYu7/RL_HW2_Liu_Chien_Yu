#!/usr/bin/env python3
"""
dqn.py
------
Minimal, readable PyTorch implementation of the Lecture 4 value-based family:

  * DQN           (Mnih et al., 2015): experience replay + target network
  * Double DQN    (van Hasselt et al., 2016): online net selects, target net evaluates
  * Dueling DQN   (Wang et al., 2016): Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)

Flags `double` and `dueling` switch the variants on/off, which is what the
bonus (a) ablation needs.  The checkpoint (.pth) stores the network
architecture next to the weights, so test.py can rebuild the model without
any extra configuration.
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(256, 256), dueling=True):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.value = nn.Sequential(nn.Linear(last, 128), nn.ReLU(), nn.Linear(128, 1))
            self.adv = nn.Sequential(nn.Linear(last, 128), nn.ReLU(), nn.Linear(128, n_actions))
        else:
            self.head = nn.Linear(last, n_actions)

    def forward(self, x):
        z = self.body(x)
        if self.dueling:
            a = self.adv(z)
            return self.value(z) + a - a.mean(dim=1, keepdim=True)
        return self.head(z)


class ReplayBuffer:
    def __init__(self, obs_dim, capacity):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(self.capacity, dtype=np.int64)
        self.rew = np.zeros(self.capacity, dtype=np.float32)
        # discount applied to max_a Q(next_obs): gamma^n, or 0 after a TRUE termination
        # (time-limit truncation still bootstraps)
        self.disc = np.zeros(self.capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0

    def add(self, o, a, r, o2, disc):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i] = o, a, r, o2
        self.disc[i] = disc
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size, size=batch)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.disc[idx])

    def state_dict(self):
        n = self.size
        return dict(obs=self.obs[:n], next_obs=self.next_obs[:n], act=self.act[:n],
                    rew=self.rew[:n], disc=self.disc[:n], ptr=self.ptr, size=n)

    def load_state_dict(self, d):
        n = min(int(d['size']), self.capacity)
        self.obs[:n], self.next_obs[:n] = d['obs'][:n], d['next_obs'][:n]
        self.act[:n], self.rew[:n], self.disc[:n] = d['act'][:n], d['rew'][:n], d['disc'][:n]
        self.size, self.ptr = n, int(d['ptr']) % self.capacity


class DQNAgent:
    def __init__(self, obs_dim, n_actions, hidden=(256, 256), dueling=True, double=True,
                 gamma=0.98, lr=1e-4, batch_size=256, buffer_size=300000, tau=0.0,
                 target_update=2000, grad_clip=10.0, device='cpu', seed=0):
        self.cfg = dict(obs_dim=obs_dim, n_actions=n_actions, hidden=list(hidden),
                        dueling=dueling, double=double, gamma=gamma, lr=lr,
                        batch_size=batch_size, buffer_size=buffer_size, tau=tau,
                        target_update=target_update, grad_clip=grad_clip)
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.q = QNetwork(obs_dim, n_actions, hidden, dueling).to(self.device)
        self.q_target = copy.deepcopy(self.q).eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(obs_dim, buffer_size)
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)
        self.n_updates = 0

    # ------------------------------------------------------------ acting
    @torch.no_grad()
    def greedy(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())

    def act(self, obs, epsilon):
        if self.py_rng.random() < epsilon:
            return self.py_rng.randrange(self.n_actions)
        return self.greedy(obs)

    # ------------------------------------------------------------ learning
    def update(self):
        c = self.cfg
        o, a, r, o2, disc = self.buffer.sample(c['batch_size'], self.rng)
        dev = self.device
        o = torch.as_tensor(o, device=dev)
        a = torch.as_tensor(a, device=dev)
        r = torch.as_tensor(r, device=dev)
        o2 = torch.as_tensor(o2, device=dev)
        disc = torch.as_tensor(disc, device=dev)

        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if c['double']:
                a2 = self.q(o2).argmax(dim=1, keepdim=True)          # select with online net
                q_next = self.q_target(o2).gather(1, a2).squeeze(1)  # evaluate with target net
            else:
                q_next = self.q_target(o2).max(dim=1).values
            target = r + disc * q_next     # disc = gamma^n (0 after termination)
        loss = F.smooth_l1_loss(q_sa, target)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c['grad_clip'])
        self.opt.step()

        self.n_updates += 1
        # Target network: hard copy every `target_update` gradient steps (Mnih et al. 2015),
        # or Polyak averaging when tau > 0.
        with torch.no_grad():
            if c['tau'] > 0.0:
                for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                    pt.mul_(1.0 - c['tau']).add_(p, alpha=c['tau'])
            elif self.n_updates % c['target_update'] == 0:
                self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item()), float(q_sa.mean().item())

    # ------------------------------------------------------------ persistence
    def save(self, path, extra=None, with_optimizer=True):
        ckpt = dict(cfg=self.cfg, q=self.q.state_dict(), q_target=self.q_target.state_dict(),
                    n_updates=self.n_updates, extra=extra or {})
        if with_optimizer:
            ckpt['opt'] = self.opt.state_dict()
        torch.save(ckpt, path)

    @staticmethod
    def load(path, device='cpu', **overrides):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = dict(ckpt['cfg'])
        cfg.update(overrides)
        agent = DQNAgent(device=device, **cfg)
        agent.q.load_state_dict(ckpt['q'])
        agent.q_target.load_state_dict(ckpt.get('q_target', ckpt['q']))
        if 'opt' in ckpt and 'lr' not in overrides:
            try:
                agent.opt.load_state_dict(ckpt['opt'])
            except ValueError:
                pass
        agent.n_updates = ckpt.get('n_updates', 0)
        return agent, ckpt.get('extra', {})
