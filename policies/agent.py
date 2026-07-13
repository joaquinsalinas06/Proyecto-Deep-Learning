from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

STAY = 4
INTERACT = 5
MOVE_ACTIONS = (0, 1, 2, 3)
OSC_WINDOW = 10
OSC_UNIQUE_MAX = 3
STUCK_THRESH = 4
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.npz"


class StudentAgent:
    def __init__(self, config=None):
        self.config = config or {}
        weights_path = self.config.get("weights", WEIGHTS_PATH)
        w = np.load(weights_path)
        self.w0, self.b0 = w["w0"], w["b0"]
        self.w1, self.b1 = w["w1"], w["b1"]
        self.w2, self.b2 = w["w2"], w["b2"]
        self.rng = np.random.RandomState(self.config.get("seed"))
        self.reset()

    def reset(self):
        self.prev_pos = None
        self.prev_action = None
        self.stuck_streak = 0
        self.escape_ticks = 0
        self.pos_history = deque(maxlen=OSC_WINDOW)
        self.interact_history = deque(maxlen=OSC_WINDOW)
        self.last_action = None
        self.action_repeat = 0
        self.interact_repeat = 0

    def act(self, obs):
        try:
            x = np.asarray(obs["obs"], dtype=np.float32)
            return self._act(x)
        except Exception:
            return STAY

    def _act(self, x):
        pos = (int(x[94]), int(x[95]))

        if self.escape_ticks > 0:
            self.escape_ticks -= 1
            self.prev_pos = pos
            action = int(self.rng.randint(4))
            self.prev_action = action
            self.pos_history.append(pos)
            self.interact_history.append(False)
            self.last_action = action
            self.action_repeat = 1
            self.interact_repeat = 0
            return action

        if self.prev_pos is not None and pos == self.prev_pos and self.prev_action in MOVE_ACTIONS:
            self.stuck_streak += 1
        else:
            self.stuck_streak = 0

        self.pos_history.append(pos)
        self.interact_history.append(False)

        oscillating = (
            len(self.pos_history) == OSC_WINDOW
            and len(set(self.pos_history)) <= OSC_UNIQUE_MAX
            and not any(self.interact_history)
        )

        if self.stuck_streak >= STUCK_THRESH or oscillating:
            self.escape_ticks = int(self.rng.randint(2, 5))
            self.stuck_streak = 0
            self.pos_history.clear()
            self.interact_history.clear()
            self.action_repeat = 0
            self.interact_repeat = 0
            self.prev_pos = pos
            action = int(self.rng.randint(4))
            self.prev_action = action
            self.last_action = action
            return action

        h0 = np.maximum(x @ self.w0 + self.b0, 0.0)
        h1 = np.maximum(h0 @ self.w1 + self.b1, 0.0)
        logits = h1 @ self.w2 + self.b2
        action = int(np.argmax(logits))

        if action == self.last_action and action in MOVE_ACTIONS:
            self.action_repeat += 1
        else:
            self.action_repeat = 0
        self.last_action = action

        if self.action_repeat >= 4 and self.stuck_streak > 0:
            self.action_repeat = 0
            action = INTERACT

        if action == INTERACT:
            self.interact_repeat += 1
        else:
            self.interact_repeat = 0

        if self.interact_repeat >= 6:
            self.interact_repeat = 0
            self.escape_ticks = int(self.rng.randint(2, 5))
            action = int(self.rng.randint(4))

        if self.interact_history:
            self.interact_history[-1] = action == INTERACT

        self.prev_pos = pos
        self.prev_action = action
        return action
