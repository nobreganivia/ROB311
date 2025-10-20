# Value Iteration for the given MDP (x=y=0.25, gamma=0.9)
import numpy as np
import pandas as pd

gamma = 0.9
x = 0.25
y = 0.25
theta = 1e-4  # termination threshold

states = ["S0","S1","S2","S3"]
A = {
    "S0": ["a1","a2"],
    "S1": ["a0"],
    "S2": ["a0"],
    "S3": ["a0"],
}

# Rewards depend only on the state
R = {"S0":0.0,"S1":0.0,"S2":1.0,"S3":10.0}

# Transition model: dict[(s,a)] -> list of (prob, s')
T = {
    ("S0","a1"): [(1.0,"S1")],
    ("S0","a2"): [(1.0,"S2")],
    ("S1","a0"): [(1-x,"S1"), (x,"S3")],
    ("S2","a0"): [(y,"S3"), (1-y,"S0")],
    ("S3","a0"): [(1.0,"S0")],
}

# Helper to compute expected next value for (s,a)
def exp_next_value(V, s, a):
    return sum(p * V[states.index(sp)] for p, sp in T[(s,a)])

# Value Iteration
V = np.zeros(len(states), dtype=float)
iters = 0
while True:
    V_new = V.copy()
    for i, s in enumerate(states):
        action_values = [R[s] + gamma * exp_next_value(V, s, a) for a in A[s]]
        V_new[i] = max(action_values)
    delta = np.max(np.abs(V_new - V))
    V = V_new
    iters += 1
    if delta < theta:
        break

# Greedy policy
pi = {}
for s in states:
    if len(A[s]) == 1:
        pi[s] = A[s][0]
    else:
        vals = {a: R[s] + gamma * exp_next_value(V, s, a) for a in A[s]}
        # tie-break toward a1 (arbitrary but deterministic)
        pi[s] = max(vals, key=lambda a: (vals[a], 1 if a == "a1" else 0))

V_star = {s: V[i] for i, s in enumerate(states)}

dfV = pd.DataFrame({"State": states, "V*": [V_star[s] for s in states]})
dfPi = pd.DataFrame({"State": states, "π*(state)": [pi[s] for s in states]})
df = dfV.merge(dfPi, on="State")
df.loc[len(df)] = ["(metadata)", f"iterations={iters}", "(—)"]

if pd.api.types.is_numeric_dtype(df["V*"]):
    df["V*"] = pd.to_numeric(df["V*"], errors="coerce").round(6)

print("\nV* and π* for the MDP (x=y=0.25, γ=0.9)\n")
print(df.to_string(index=False))

