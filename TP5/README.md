# TP5 - ROB311
[This TP](ROB311%20-%20RL.pdf) gives us a basic idea of how Reinforcement Learning principles work.

## Learning Case Scenario
To illustrate it, we'll be answering some questions based on this diagram of state transition and actions.

![State Action Diagram](StateAction_diagram.png)

| Transition Probabilities | State Rewards |
| --- | --- |
| ![](TransitionProbabilities.png) | ![](Reward.png) |

## Synthetic Description

**States:** S0, S1, S2, S3

**Transitions:**
- S0 ==a1==> S1 (deterministic)
- S0 ==a2==> S2 (deterministic)
- S1 ==a0==> S1 (prob: 1-x) or S3 (prob: x)
- S2 ==a0==> S3 (prob: y) or S0 (prob: 1-y)
- S3 ==a0==> S0 (deterministic)

**Rewards:**
| State | Reward |
| --- | --- |
| S0 | 0 |
| S1 | 0 |
| S2 | 1 |
| S3 | 10 |

## Questions

### Question 1: Possible Policies

Enumerate all possible policies.

**Answer:** There are 2 possible policies since only S0 has multiple available actions (a1 or a2). All other states have only one action available (a0).

| Policy | S0 | S1 | S2 | S3 |
| --- | --- | --- | --- | --- |
| $\pi_1$ | a1 | a0 | a0 | a0 |
| $\pi_2$ | a2 | a0 | a0 | a0 |

### Question 2: Bellman Optimality Equations

The Bellman optimality equation is:

```math
\begin{aligned}
V^*(s) &= R(s) + \max_a \gamma \sum_{s'} T(s,a,s') V^*(s') \\
V^*(s_0) &= \gamma \max\{V^*(s_1), V^*(s_2)\} \\
V^*(s_1) &= \gamma [(1-x) V^*(s_1) + x V^*(s_3)] \\
V^*(s_2) &= 1 + \gamma [y V^*(s_3) + (1-y) V^*(s_0)] \\
V^*(s_3) &= 10 + \gamma V^*(s_0)
\end{aligned}
```

### Question 3: Optimal Policy for π*($S_0$) = $a_2$

Is there a value for x such that for all $\gamma$ ∈ [0,1) and y ∈ [0,1], $\pi$*($S_0$) = $a_2$?

When x = 0, state $S_1$ becomes a trap that gives no reward and never reaches a rewarding state $S_3$. In the other hand, $S_2$ gives someand leaves open the opportunity to reach $S_3$ which has the greates reward. 

Due to this, V*($S_2$) > V*($S_1$) for all $\gamma$ and y, making $\pi$*($S_0$) = $a_2$ optimal.

### Question 4: Optimal Policy for π*($S_0$) = $a_1$
Is there a value for y such that for all x > 0 and $\gamma$ ∈ [0,1], $\pi$*($S_0$) = $a_1$?

When y = 0, $a_2$ from $S_0$ leads to $S_2$, which then cycles back to $S_0$ with only a reward of 1, never reaching the state $S_3$ that would give a greater reward. Meanwhile, taking action $a_1$ leads to $S_1$, which (for any x > 0) has a positive probability of reaching $S_3$ with reward 10, making $\pi$*($S_0$) = $a_1$ optimal.

### Question 5: Value Iteration Implementation

**Setup.** Consider the following MDP with discount factor \( \gamma = 0.9 \), transition parameters \( x = 0.25 \) and \( y = 0.25 \), and stopping tolerance \( \theta = 10^{-4} \).  
States: \( \{S0, S1, S2, S3\} \).  
Available actions:  
- \( A(S0) = \{a1, a2\} \)  
- \( A(S1) = A(S2) = A(S3) = \{a0\} \)

State rewards: \( R(S0)=0 \), \( R(S1)=0 \), \( R(S2)=1 \), \( R(S3)=10 \).

Non-zero transitions:  
- \( T(S0,a1) = S1 \) (deterministic)  
- \( T(S0,a2) = S2 \) (deterministic)  
- \( T(S1,a0) = (1-x)\,S1 \) or \( x\,S3 \)  
- \( T(S2,a0) = y\,S3 \) or \( (1-y)\,S0 \)  
- \( T(S3,a0) = S0 \) (deterministic)

**Algorithm.** We apply *Value Iteration*, updating
\[
V_{k+1}(s) \;=\; \max_{a\in A(s)} \Big\{ R(s) \;+\; \gamma \sum_{s'} P(s'\mid s,a)\, V_k(s') \Big\}
\]
until \( \max_s |V_{k+1}(s)-V_k(s)| < \theta \).  
For states with multiple actions (only \( S0 \)), ties are broken in favor of **a1** to keep the result deterministic.

**Results (x=y=0.25, \( \gamma=0.9 \))**  
Converged in **93 iterations**. The optimal value function \( V^* \) and greedy policy \( \pi^* \) are:

| State |     V*     | \( \pi^*(\text{state}) \) |
|:-----:|-----------:|:-------------------------:|
|  S0   | 14.184744  | a1 |
|  S1   | 15.760926  | a0 |
|  S2   | 15.697003  | a0 |
|  S3   | 22.766180  | a0 |
| (metadata) | iterations=93 | (—) |

**Remarks.**
- \( S0 \) selects **a1** because it leads directly to \( S1 \), which has a chance to transition to \( S3 \)—the high-reward state—yielding a higher expected return than going to \( S2 \) via **a2** under \( x=y=0.25 \).
- All other states have a single available action (**a0**).