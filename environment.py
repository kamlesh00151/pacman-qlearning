"""
environment.py - Pacman Grid Environment
"""
import numpy as np
import random

MAZE = [
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,2,2,2,2,2,2,2,2,1,1,2,2,2,2,2,2,2,2,1],
    [1,2,1,1,2,1,1,1,2,1,1,2,1,1,1,2,1,1,2,1],
    [1,2,1,1,2,1,1,1,2,1,1,2,1,1,1,2,1,1,2,1],
    [1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1],
    [1,2,1,1,2,1,2,1,1,1,1,1,1,2,1,2,1,1,2,1],
    [1,2,2,2,2,1,2,2,2,1,1,2,2,2,1,2,2,2,2,1],
    [1,1,1,1,2,1,1,0,0,0,0,0,0,1,1,2,1,1,1,1],
    [1,1,1,1,2,1,0,0,1,1,1,1,0,0,1,2,1,1,1,1],
    [1,1,1,1,2,1,0,1,1,0,0,1,1,0,1,2,1,1,1,1],
    [0,0,0,0,2,0,0,1,0,0,0,0,1,0,0,2,0,0,0,0],
    [1,1,1,1,2,1,0,1,1,1,1,1,1,0,1,2,1,1,1,1],
    [1,1,1,1,2,1,0,0,1,1,1,1,0,0,1,2,1,1,1,1],
    [1,1,1,1,2,1,0,0,0,0,0,0,0,0,1,2,1,1,1,1],
    [1,2,2,2,2,2,2,2,2,1,1,2,2,2,2,2,2,2,2,1],
    [1,2,1,1,2,1,1,1,2,1,1,2,1,1,1,2,1,1,2,1],
    [1,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2,1,2,2,1],
    [1,1,2,1,2,1,2,1,1,1,1,1,1,2,1,2,1,2,1,1],
    [1,2,2,2,2,1,2,2,2,1,1,2,2,2,1,2,2,2,2,1],
    [1,2,1,1,1,1,1,1,2,1,1,2,1,1,1,1,1,1,2,1],
    [1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
]

ACTIONS = [(-1,0),(1,0),(0,-1),(0,1)]  # up, down, left, right
NUM_ACTIONS = 4

class Ghost:
    def __init__(self, row, col):
        self.row = row
        self.col = col
        self.start = (row, col)

    def move(self, grid):
        rows, cols = len(grid), len(grid[0])
        options = []
        for dr, dc in ACTIONS:
            nr, nc = self.row+dr, self.col+dc
            if 0<=nr<rows and 0<=nc<cols and grid[nr][nc] != 1:
                options.append((nr,nc))
        if options:
            self.row, self.col = random.choice(options)

    def reset(self):
        self.row, self.col = self.start

class PacmanEnv:
    def __init__(self):
        self.base_maze = [row[:] for row in MAZE]
        self.rows = len(MAZE)
        self.cols = len(MAZE[0])
        self.total_food = sum(cell==2 for row in MAZE for cell in row)
        self.ghosts = [
            Ghost(9, 9), Ghost(9, 10), Ghost(10, 9)
        ]
        # State: (pac_row, pac_col, g0_row, g0_col, g1_row, g1_col, g2_row, g2_col)
        self.state_space = (self.rows, self.cols) * (1 + len(self.ghosts))
        self.reset()

    def reset(self):
        self.maze = [row[:] for row in self.base_maze]
        self.pac_row, self.pac_col = 17, 9
        for g in self.ghosts:
            g.reset()
        self.food_eaten = 0
        self.score = 0
        self.steps = 0
        self.done = False
        return self._state()

    def _state(self):
        state = [self.pac_row, self.pac_col]
        for g in self.ghosts:
            state += [g.row, g.col]
        return tuple(state)

    def step(self, action):
        if self.done:
            return self._state(), 0, True, {}
        dr, dc = ACTIONS[action]
        nr, nc = self.pac_row+dr, self.pac_col+dc
        reward = -1
        self.steps += 1

        if 0<=nr<self.rows and 0<=nc<self.cols and self.maze[nr][nc] != 1:
            self.pac_row, self.pac_col = nr, nc

        if self.maze[self.pac_row][self.pac_col] == 2:
            self.maze[self.pac_row][self.pac_col] = 0
            self.food_eaten += 1
            self.score += 10
            reward += 10

        if self.food_eaten == self.total_food:
            reward += 500
            self.done = True

        for g in self.ghosts:
            g.move(self.maze)

        if any(g.row==self.pac_row and g.col==self.pac_col for g in self.ghosts):
            reward = -200
            self.score -= 200
            self.done = True

        if self.steps >= 500:
            self.done = True

        return self._state(), reward, self.done, {"score": self.score, "food": self.food_eaten}
