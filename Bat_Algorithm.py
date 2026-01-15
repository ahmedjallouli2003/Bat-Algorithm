# bat_algorithm_example.py
# Author: Ahmed Jalouli
# Description: Simple Python implementation of Bat Algorithm
# Objective: Minimize f(x, y) = x^2 + y^2

import numpy as np

# -----------------------------
# Objective function
# -----------------------------
def objective_function(x):
    """
    Input: x -> numpy array [x, y]
    Output: scalar fitness value
    """
    return x[0]**2 + x[1]**2

# -----------------------------
# Bat Algorithm Parameters
# -----------------------------
n_bats = 3          # Number of bats (population size)
n_iterations = 5    # Number of iterations
A = 1.0             # Loudness
r = 0.1             # Pulse rate
alpha = 0.9         # Loudness update factor
gamma = 0.9         # Pulse rate update factor
f_min, f_max = 0, 2 # Frequency range
lb = -5             # Lower bound
ub = 5              # Upper bound

# -----------------------------
# Initialize bats
# -----------------------------
# Random positions in 2D
positions = np.random.uniform(lb, ub, (n_bats, 2))
velocities = np.zeros((n_bats, 2))
fitness = np.array([objective_function(pos) for pos in positions])

# Identify the best initial solution
best_idx = np.argmin(fitness)
best_position = positions[best_idx].copy()
best_fitness = fitness[best_idx]

print("Initial Positions:\n", positions)
print("Initial Fitness:\n", fitness)
print("Best Initial Position:", best_position)
print("Best Initial Fitness:", best_fitness)

# -----------------------------
# Main Bat Algorithm Loop
# -----------------------------
for t in range(n_iterations):
    for i in range(n_bats):
        # -------------------------
        # Update frequency
        # -------------------------
        f = f_min + (f_max - f_min) * np.random.rand()
        
        # -------------------------
        # Update velocity
        # -------------------------
        velocities[i] = velocities[i] + (positions[i] - best_position) * f
        
        # -------------------------
        # Update position
        # -------------------------
        positions[i] = positions[i] + velocities[i]
        positions[i] = np.clip(positions[i], lb, ub)  # Keep within bounds
        
        # -------------------------
        # Local search
        # -------------------------
        if np.random.rand() > r:
            epsilon = np.random.uniform(-1, 1, size=2)
            positions[i] = best_position + epsilon * A
        
        # -------------------------
        # Evaluate fitness
        # -------------------------
        f_new = objective_function(positions[i])
        
        # -------------------------
        # Accept new solution
        # -------------------------
        if f_new < fitness[i] and np.random.rand() < A:
            positions[i] = positions[i]
            fitness[i] = f_new
            A = alpha * A  # Update loudness
            r = r * (1 - np.exp(-gamma * t))  # Update pulse rate
        
        # -------------------------
        # Update global best
        # -------------------------
        if f_new < best_fitness:
            best_position = positions[i].copy()
            best_fitness = f_new
    
    # Print iteration results
    print(f"\nIteration {t+1}")
    print("Positions:\n", positions)
    print("Fitness:\n", fitness)
    print("Best Position:", best_position)
    print("Best Fitness:", best_fitness)

print("\nOptimization Completed")
print("Final Best Position:", best_position)
print("Final Best Fitness:", best_fitness)
