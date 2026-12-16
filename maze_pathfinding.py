# CS541 Project - Xiaoran Wu and Jiahao Liu
# Python script exported from the original Jupyter notebook.
# Dependencies: numpy, pandas, matplotlib, IPython
# Run: python maze_pathfinding.py


# %% [markdown]
# #CS541 Project
# Xiaoran Wu
# 
# Jiahao Liu

# %% [markdown]
# #The Problem:
# 
# In the video game industry, pathfinding for Non-Player Characters (NPCs) has always been a challenging topic. Traditional algorithms, such as A*, are widely used because they are efficient and reliable. However, they have limitations in complex and dynamic environments.

# %% [markdown]
# #Statement:
# 
# In this project, we aim to develop an AI model that uses Reinforcement Learning (RL) to help NPCs learn how to navigate through mazes and find efficient paths. The goal is to train an NPC that can adapt to different maze layouts without relying on predefined paths.

# %%
import random

from collections import deque
from heapq import heappush, heappop
from time import perf_counter

import pandas as pd
import numpy as np
from IPython.display import display

# %% [markdown]
# #1.1: Maze Generator

# %%


# ========================================
# 1. Generate a maze using Randomized DFS
# ========================================

def generate_maze(size=7):

    # The smallest maze is 5x5, plus the surrounding walls the smallest length of a sides is 7
    # Maze size must be odd and at least 7
    if size < 7 or size % 2 == 0:
        raise ValueError("Maze size must be an odd number >= 7.")

    # 1 = wall, 0 = open path
    maze = [[1] * size for _ in range(size)]

    # Start the DFS algorithm at (1, 1)
    current = (1, 1)
    maze[1][1] = 0

    # Stack for DFS backtracking
    stack = [current]

    # Move two cells at a time
    directions = [
        (-2, 0),   # Up
        (2, 0),    # Down
        (0, -2),   # Left
        (0, 2)     # Right
    ]

    while stack:

        row, col = stack[-1]
        neighbors = []

        # Find unvisited neighboring cells
        for dr, dc in directions:

            new_row = row + dr
            new_col = col + dc

            # Stay inside the maze boundary
            if 1 <= new_row < size - 1 and 1 <= new_col < size - 1:

                # A wall means this target cell is unvisited
                if maze[new_row][new_col] == 1:
                    neighbors.append((new_row, new_col))

        if neighbors:

            # Randomly choose an unvisited neighbor
            new_row, new_col = random.choice(neighbors)

            # Remove the wall between the two cells
            wall_row = (row + new_row) // 2
            wall_col = (col + new_col) // 2

            maze[wall_row][wall_col] = 0
            maze[new_row][new_col] = 0

            # Visit the new cell
            stack.append((new_row, new_col))

        else:

            # No unvisited neighbors: backtrack
            stack.pop()

    # ========================================
    # 2. Choose start and goal
    # ========================================

    start = (1, 1)
    goal = (size - 2, size - 2)

    return maze, start, goal


# ========================================
# 3. Verify the maze using BFS
# ========================================

def bfs_check(maze, start, goal):

    rows = len(maze)
    cols = len(maze[0])

    # Check if start and goal are open cells
    if maze[start[0]][start[1]] != 0:
        return False

    if maze[goal[0]][goal[1]] != 0:
        return False

    # BFS uses a queue
    queue = deque([start])

    # Keep track of visited cells
    visited = {start}

    directions = [
        (-1, 0),   # Up
        (1, 0),    # Down
        (0, -1),   # Left
        (0, 1)     # Right
    ]

    while queue:

        row, col = queue.popleft()

        # Goal reached
        if (row, col) == goal:
            return True

        # Check neighboring cells
        for dr, dc in directions:

            new_row = row + dr
            new_col = col + dc

            # Check maze boundaries
            if 0 <= new_row < rows and 0 <= new_col < cols:

                next_cell = (new_row, new_col)

                # Only visit open and unvisited cells
                if maze[new_row][new_col] == 0 and next_cell not in visited:

                    visited.add(next_cell)
                    queue.append(next_cell)

    # BFS finished without finding the goal
    return False


# ========================================
# 4. Display the maze
# ========================================

def print_maze(maze, start, goal):

    for row in range(len(maze)):

        line = ""

        for col in range(len(maze[row])):

            position = (row, col)

            if position == start:
                line += "S "

            elif position == goal:
                line += "G "

            elif maze[row][col] == 1:
                line += "# "

            else:
                line += ". "

        print(line)


# ========================================
# 5. Main program
# ========================================

def main():

    # Support all three sizes
    maze_sizes = [7, 11, 17]

    for size in maze_sizes:

        real_size = size - 2

        print("=" * 40)
        print(f"Generating {real_size}x{real_size} Maze")
        print("=" * 40)

        # Generate maze using DFS
        maze, start, goal = generate_maze(size)

        # Display maze
        print_maze(maze, start, goal)

        # Verify with BFS
        valid = bfs_check(maze, start, goal)

        print()
        print("Maze Size:", f"{real_size}x{real_size}")
        print("Start:", start)
        print("Goal:", goal)
        print("BFS Valid Path:", valid)

        # Confirm maze is solvable
        if not valid:
            raise RuntimeError("Generated maze is not solvable!")

        print()

    print("All mazes generated successfully!")


if __name__ == "__main__":
    main()

# %% [markdown]
# #1.2 Maze Pathfinder

# %%
# Moving directions
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def generate_test_maze(interior_size):
    # Keep the original DFS generator; extend even interiors by one row/column.
    odd_size = interior_size if interior_size % 2 else interior_size - 1
    maze, start, goal = generate_maze(odd_size + 2)
    if interior_size % 2 == 0:
        for row in maze:
            row.append(1)
        maze.append([1] * len(maze[0]))
        r, c = goal
        maze[r][c + 1] = 0
        maze[r + 1][c + 1] = 0
        goal = (r + 1, c + 1)
    return maze, start, goal

def neighbors(maze, node):
    r, c = node
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(maze) and 0 <= nc < len(maze[0]) and maze[nr][nc] == 0:
            yield (nr, nc)

def reconstruct_path(parent, goal):
    path = []
    while goal is not None:
        path.append(goal)
        goal = parent[goal]
    return path[::-1]

# The manhattan dist in a maze
def manhattan(node, goal):
    return abs(node[0] - goal[0]) + abs(node[1] - goal[1])

# Use BFS to find out the shortest path (the ground truth)
def bfs_shortest_path(maze, start, goal):
    queue = deque([start])
    parent = {start: None}
    expanded = 0
    while queue:
        current = queue.popleft()
        expanded += 1
        if current == goal:
            return reconstruct_path(parent, goal), expanded
        for nxt in neighbors(maze, current):
            if nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)
    return None, expanded

def valid_path(maze, path, start, goal):
    return (path is not None and path[0] == start and path[-1] == goal
            and all(0 <= r < len(maze) and 0 <= c < len(maze[0]) and maze[r][c] == 0 for r,c in path)
            and all(manhattan(a,b) == 1 for a,b in zip(path,path[1:])))

test_sizes = [5, 9, 15]

# %% [markdown]
# #Part 2: A*

# %%
def astar(maze, start, goal):
    frontier = [(manhattan(start, goal), 0, start)]
    g_score = {start: 0}
    parent = {start: None}
    expanded = 0
    while frontier:
        f, g, current = heappop(frontier)
        if g != g_score[current]:
            continue
        expanded += 1
        if current == goal:
            return reconstruct_path(parent, goal), expanded
        for nxt in neighbors(maze, current):
            new_g = g + 1
            if new_g < g_score.get(nxt, float('inf')):
                g_score[nxt] = new_g
                parent[nxt] = current
                heappush(frontier, (new_g + manhattan(nxt, goal), new_g, nxt))
    return None, expanded

# %%
def evaluate_astar(trials=100):
    results = []
    for size in test_sizes:
        lengths, a_nodes, b_nodes, a_times, b_times = [], [], [], [], []
        success = optimal = 0
        for trial in range(trials):
            random.seed(42 + trial)
            maze, start, goal = generate_test_maze(size)
            t = perf_counter()
            a_path, a_count = astar(maze, start, goal)
            a_times.append((perf_counter()-t)*1000)
            t = perf_counter()
            b_path, b_count = bfs_shortest_path(maze, start, goal)
            b_times.append((perf_counter()-t)*1000)
            assert valid_path(maze,b_path,start,goal)
            a_nodes.append(a_count)
            b_nodes.append(b_count)
            lengths.append(len(b_path)-1)
            if valid_path(maze,a_path,start,goal):
                success += 1
                optimal += len(a_path) == len(b_path)
        mean = lambda x: sum(x)/len(x)
        results.append((size, success/trials, optimal/trials, mean(lengths), mean(a_nodes), mean(b_nodes), mean(a_times), mean(b_times)))
    return results

# %%
# Single-maze comparison and visualization
import matplotlib.pyplot as plt
for size in test_sizes:
    random.seed(42)
    maze, start, goal = generate_test_maze(size)
    a_path, a_nodes = astar(maze, start, goal)
    b_path, b_nodes = bfs_shortest_path(maze, start, goal)
    print(f"{size}x{size}: A*={len(a_path)-1} moves, BFS={len(b_path)-1} moves, expanded={a_nodes}/{b_nodes}")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, path, name in zip(axes, (a_path,b_path), ("A*", "BFS")):
        ax.imshow(maze, cmap="binary", vmin=0, vmax=1)
        ax.plot([c for r,c in path], [r for r,c in path], color="tab:blue", linewidth=2)
        ax.scatter([start[1],goal[1]], [start[0],goal[0]], c=["green","red"])
        ax.set_title(f"{name}: {len(path)-1} moves")
        ax.axis("off")
    plt.show()

# %%
# Evaluate 100 mazes per size
results = evaluate_astar(100)

# Create DataFrame
df = pd.DataFrame(results, columns=[
    "Maze Size",
    "Success Rate",
    "Optimality Rate",
    "Mean Shortest Moves",
    "A* Nodes",
    "BFS Nodes",
    "A* Time (ms)",
    "BFS Time (ms)"
])

# Format maze size
df["Maze Size"] = df["Maze Size"].apply(lambda x: f"{x}x{x}")

# Display formatted table
display(df.style.format({
    "Success Rate": "{:.0%}",
    "Optimality Rate": "{:.0%}",
    "Mean Shortest Moves": "{:.2f}",
    "A* Nodes": "{:.2f}",
    "BFS Nodes": "{:.2f}",
    "A* Time (ms)": "{:.4f}",
    "BFS Time (ms)": "{:.4f}"
}).hide(axis="index"))

# %% [markdown]
# For mazed generated by DFS, the A* usually takes longer time to find the goal than the BFS, but if there are several different path to the goal, the A* is faster.

# %% [markdown]
# #Part 3: Q-Learning

# %%
# Q-Learning Model
import numpy as np

class MazeEnvironment:
    def __init__(self, maze, start, goal):
        self.maze, self.start, self.goal = maze, start, goal
        self.max_steps = 4 * (len(maze)-2) * (len(maze[0])-2)
        self.reset()

    def reset(self):
        self.state = self.start
        self.steps = 0
        return self.state

    def step(self, action):
        r, c = self.state
        dr, dc = DIRECTIONS[action]
        nxt = (r + dr, c + dc)
        collision = nxt not in neighbors(self.maze, self.state)
        if not collision:
            self.state = nxt
        self.steps += 1
        reached = self.state == self.goal
        reward = 100 if reached else (-5 if collision else -1)
        done = reached or self.steps >= self.max_steps
        return self.state, reward, done, collision

class QLearningAgent:
    def __init__(self, maze, alpha=0.1, gamma=0.999, seed=42):
        self.Q = np.zeros((len(maze), len(maze[0]), len(DIRECTIONS)))
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(len(DIRECTIONS)))
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, terminal):
        target = reward if terminal else reward + self.gamma * np.max(self.Q[next_state])
        self.Q[state][action] += self.alpha * (target - self.Q[state][action])

# %% [markdown]
# #3.2 Q-Learning training — random starts

# %%
Q_EPISODES = 3000
Q_TRIALS = 100
TIMING_REPEATS = 20

def open_positions(maze, goal):
    return [(r,c) for r,row in enumerate(maze) for c,cell in enumerate(row)
            if cell == 0 and (r,c) != goal]

def train_q_learning(env, agent, episodes=Q_EPISODES):
    history = []
    original_start = env.start
    positions = open_positions(env.maze, env.goal)
    t0 = perf_counter()
    for episode in range(episodes):
        env.start = positions[int(agent.rng.integers(len(positions)))]
        state = env.reset()
        epsilon = max(0.1, 0.997 ** episode)
        reward_sum = 0
        done = False
        while not done:
            action = agent.choose_action(state, epsilon)
            nxt, reward, done, collision = env.step(action)
            agent.update(state, action, reward, nxt, nxt == env.goal)
            state = nxt
            reward_sum += reward
        history.append((episode+1, reward_sum, state == env.goal, env.steps))
    env.start = original_start
    return pd.DataFrame(history, columns=['Episode','Reward','Success','Steps']), perf_counter()-t0

q_models, q_training_mazes, q_histories, q_training_times = {}, {}, {}, {}
for size in test_sizes:
    random.seed(42)
    maze, start, goal = generate_test_maze(size)
    agent = QLearningAgent(maze)
    history, seconds = train_q_learning(MazeEnvironment(maze,start,goal), agent)
    q_models[size] = agent
    q_training_mazes[size] = (maze,start,goal)
    q_histories[size] = history
    q_training_times[size] = seconds
    print(f'{size}x{size}: {seconds:.2f}s, last 100 success: {history.Success.tail(100).mean():.1%}')

for metric in ['Reward','Success']:
    plt.figure(figsize=(8,4))
    for size, history in q_histories.items():
        plt.plot(history.Episode, history[metric].rolling(100).mean(), label=f'{size}x{size}')
    plt.xlabel('Episode'); plt.ylabel(f'{metric} (100-episode mean)'); plt.legend(); plt.tight_layout(); plt.show()

# %%
from statistics import median

q_policies, q_policy_times = {}, {}

for size, agent in q_models.items():
    t0 = perf_counter()
    q_policies[size] = np.argmax(agent.Q, axis=-1).tolist()
    q_policy_times[size] = perf_counter()-t0

def make_random_start_cases(trials=Q_TRIALS, seed=2026):
    rng = random.Random(seed)
    cases = []
    for size,(maze, original, goal) in q_training_mazes.items():
        positions = [p for p in open_positions(maze,goal) if p != original]
        starts = rng.sample(positions,min(trials,len(positions)))
        starts += rng.choices(positions,k=trials-len(starts))
        cases.extend((size,i,maze,start,goal) for i,start in enumerate(starts))
    return cases

def policy_next(start, policy):
    r,c = start
    action = policy[r][c]
    if action < 0: return None
    dr,dc = DIRECTIONS[action]
    return r+dr,c+dc

def policy_path(maze,start,goal,policy):
    path = [start]
    visited = {start}
    while path[-1] != goal:
        nxt = policy_next(path[-1],policy)
        if nxt is None or nxt in visited: return None
        r,c = nxt
        if not (0 <= r < len(maze) and 0 <= c < len(maze[0]) and maze[r][c] == 0):
            return None
        path.append(nxt)
        visited.add(nxt)
    return path

def benchmark(fn,repeats=TIMING_REPEATS):
    fn()  # warm-up, not timed
    samples = []
    for _ in range(repeats):
        t0 = perf_counter()
        result = fn()
        samples.append((perf_counter()-t0)*1e6)
    return result, median(samples)

q_test_cases = make_random_start_cases()
print(f'{len(q_test_cases)} paired test cases')

# %%
def compare_algorithms(cases):
    rows = []
    rng = random.Random(123)
    for size,trial,maze,start,goal in cases:
        truth,_ = bfs_shortest_path(maze,start,goal)
        shortest = len(truth)-1
        def search_path(solver): return solver(maze,start,goal)[0]
        def search_first(solver):
            path = search_path(solver)
            return path[1] if path and len(path)>1 else None
        methods = [
            ('BFS', lambda: search_path(bfs_shortest_path), lambda: search_first(bfs_shortest_path)),
            ('A*', lambda: search_path(astar), lambda: search_first(astar)),
            ('Q-Learning', lambda: policy_path(maze,start,goal,q_policies[size]), lambda: policy_next(start,q_policies[size])),
        ]
        rng.shuffle(methods)
        for name, full, first in methods:
            path, total_us = benchmark(full)
            nxt, first_us = benchmark(first)
            success = bool(valid_path(maze,path,start,goal))
            steps = len(path)-1 if success else np.nan
            rows.append({'Maze Size':size,'Trial':trial,'Start':start,'Algorithm':name,
                'Success':success,'Optimal':success and steps==shortest,
                'Shortest Moves':shortest,'Steps':steps,
                'Efficiency':shortest/steps if success else 0.0,
                'First Action Optimal':nxt == truth[1] or (nxt in set(neighbors(maze,start)) and manhattan(start,nxt)==1 and len(bfs_shortest_path(maze,nxt,goal)[0])-1==shortest-1),
                'First Action (us)':first_us,'Full Path (us)':total_us})
    return pd.DataFrame(rows)

comparison_results = compare_algorithms(q_test_cases)
summary = comparison_results.groupby(['Maze Size','Algorithm']).agg(**{
    'Trials':('Success','size'), 'Unique Starts':('Start','nunique'),
    'Success Rate':('Success','mean'), 'Optimality Rate':('Optimal','mean'),
    'Mean Shortest Moves':('Shortest Moves','mean'), 'Mean Steps':('Steps','mean'),
    'Path Efficiency':('Efficiency','mean'), 'First Action Accuracy':('First Action Optimal','mean'),
    'First Action (us)':('First Action (us)','mean'), 'Full Path (us)':('Full Path (us)','mean')
}).reset_index()
formats = {k:'{:.1%}' for k in ['Success Rate','Optimality Rate','Path Efficiency','First Action Accuracy']}
formats.update({k:'{:.3f}' for k in ['First Action (us)','Full Path (us)','Mean Steps','Mean Shortest Moves']})
display(summary.style.format(formats,na_rep='N/A').hide(axis='index'))

# %%
order = ['BFS','A*','Q-Learning']
for metric in ['Success Rate','Optimality Rate','Path Efficiency','First Action Accuracy','First Action (us)','Full Path (us)']:
    chart = summary.pivot(index='Maze Size',columns='Algorithm',values=metric).reindex(columns=order)
    ax = chart.plot(kind='bar',figsize=(9,4),rot=0)
    ax.set_ylabel(metric); ax.set_title(metric+' — random starts')
    if metric.endswith('(us)'): ax.set_yscale('log')
    else: ax.set_ylim(0,1.05)
    plt.tight_layout(); plt.show()
