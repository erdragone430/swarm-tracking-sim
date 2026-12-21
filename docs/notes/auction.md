# The ε-auction algorithm

**Code:** `src/swarmtrack/decision/assignment.py` (`auction`; `hungarian` and `greedy` for comparison).

## What it is
An assignment solver that works like a market (Bertsekas, 1979). Persons (here: beam slots) bid for objects (tracks), each with value $a_{ij}$. Each object has a price $p_j$, starting at 0. An unassigned person $i$:
1. finds its best object $j^* = \arg\max_j (a_{ij} - p_j)$, with net value $w_1$, and the second-best net value $w_2$;
2. raises $p_{j^*}$ by $w_1 - w_2 + \varepsilon$, the most it could pay and still prefer $j^*$, plus ε;
3. takes $j^*$; the previous holder becomes unassigned and bids again.

It stops when every person holds an object. The smaller side bids, so rectangular problems work in either orientation.

## Why it is needed
The Hungarian algorithm is optimal but centralized and O(n³). The auction is the same optimization written as local bids and prices, so it **distributes naturally**: each agent bids for itself and only prices are shared. That matters later (T16, decentralized swarms).

## Key fact: ε-optimality
At termination every person is within ε of its best net value (ε-complementary slackness). The total value is then within **n·ε of the optimum**, with n the number of persons. If all values are integers and ε < 1/n, the result is exactly optimal. The `+ε` is what guarantees progress: without it, two persons could keep bidding for the same object without raising its price.

Test: `test_auction_matches_hungarian_eps` (random matrices, square and both rectangular shapes, total ≥ optimum − n·ε).

## Failure modes and costs
- The number of bidding rounds grows like (max value)/ε. A tiny ε is exact but slow; ε-scaling (start large, shrink) is the standard fix, not implemented here.
- Ties between equal-value objects make w₁ − w₂ = 0, so each bid raises the price by only ε. That is slow but still correct.
- In the study, auction and Hungarian give the same results within the bound (OSPA difference +0.018 ± 0.026 m; [sensor_management.md](sensor_management.md)).
