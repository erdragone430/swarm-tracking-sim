# Global nearest neighbour (GNN) association

**Code:** `src/swarmtrack/association/gnn.py` (`associate`); used in `Tracker.step`. Hungarian solver: `scipy.optimize.linear_sum_assignment`.

## What it is
Given the gated distance matrix $d^2_{ij}$ (tracks × measurements), GNN picks the **single best joint assignment**: each track gets at most one measurement and each measurement at most one track, minimizing the total cost.

## Why we need it
When tracks are close, "each track takes its nearest measurement" (local NN) can give two tracks the same detection. Solving the problem globally avoids that conflict.

## Key equations
$$\min_{a}\ \sum_{(i,j)\in a} c_{ij},\qquad c_{ij} = \begin{cases} d^2_{ij} & \text{in gate} \\ \text{big}=10^6 & \text{otherwise}\end{cases}$$
The Hungarian algorithm solves this in $O(n^3)$ for rectangular matrices too. Pairs that end up on a "big" entry are thrown away. Tracks without a measurement count a **miss**. Measurements without a track become **new tentative tracks**.

Because "big" is far larger than any feasible sum, the solver first maximizes the *number* of in-gate pairs, and only then minimizes their total $d^2$.

## Intuition
GNN commits to one hard decision per scan. If that decision is right, it is optimal and cheap. If it is wrong, nothing can undo it.

## Failure modes
- **Hard decisions in dense clutter.** A wrong assignment pulls the track off the target ("track seduction"), and the error compounds over the next scans. JPDA (task T07) instead averages over all assignments, weighted by their probability.
- **Cost without $\ln|S|$.** The statistically proper cost is the negative log-likelihood, $d^2 + \ln|2\pi S|$. Using only $d^2$ favours uncertain tracks: their large $S$ makes everything look close. This is a known approximation of the current code.
- **Crossing targets.** When two tracks overlap, assignment is close to a coin toss, which produces ID switches.
- **Scaling.** The dense $T \times M$ Hungarian is $O(n^3)$. For hundreds of targets, the problem should be split into independent gate clusters (task T08).
