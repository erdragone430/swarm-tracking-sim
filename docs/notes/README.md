# Learning notes

Short notes, one per component: what it is, why it is needed, the key equations and the intuition behind them, and how it fails. They are written for a reader who knows linear algebra and probability but not tracking.

All results with their numbers and commands: [findings.md](findings.md).

**Suggested reading order** (follows the data flow):

1. [scenario.md](scenario.md): the simulated world (targets, detections, clutter)
2. [cv_model.md](cv_model.md): how targets are assumed to move
3. [radar_sensor.md](radar_sensor.md): what the radar measures
4. [kalman.md](kalman.md) → [ekf.md](ekf.md) → [ukf.md](ukf.md): estimating one target; [ct_model.md](ct_model.md) → [imm.md](imm.md): several motion models at once; [sensor_interface.md](sensor_interface.md): what every sensor provides; [multi_sensor_fusion.md](multi_sensor_fusion.md): several radars, one tracker; [camera_sensor.md](camera_sensor.md): bearing-only cameras, triangulation, ghosts; [jpda.md](jpda.md): probabilistic association and the likelihood-ratio cost; [scaling.md](scaling.md): fast gating, KD-tree, per-component assignment; [cpp_acceleration.md](cpp_acceleration.md): batched C++ gating kernel and backend benchmark
5. [gating.md](gating.md) → [gnn.md](gnn.md): which measurement belongs to which track
6. [track_management.md](track_management.md): how many targets there are; [track_initialization.md](track_initialization.md): how a new track starts
7. [maneuvering_targets.md](maneuvering_targets.md): turns and accelerations in the truth
8. [metrics.md](metrics.md): scoring a multi-target tracker
9. [consistency.md](consistency.md): checking that a filter's uncertainty is honest
10. [visualization.md](visualization.md): animations and plots
11. [experiments.md](experiments.md): Monte Carlo, seeds, paired comparisons and confidence intervals
12. [sensor_management.md](sensor_management.md) → [auction.md](auction.md): deciding where sensors look (Level 2)
13. [drones.md](drones.md): moving sensor platforms (Level 3) → [closed_loop.md](closed_loop.md): sense → decide → act
14. [decentralized_fusion.md](decentralized_fusion.md) → [covariance_intersection.md](covariance_intersection.md): one tracker per drone, exchanging tracks; then [shared_evidence.md](shared_evidence.md): also sharing looks and unconfirmed tracks
15. [swarm_scaling.md](swarm_scaling.md): drones × targets × link quality
16. [gnn_assignment.md](gnn_assignment.md): learning beam assignment with a graph neural network (Level 4)
17. [urban_pursuit.md](urban_pursuit.md): camera drones that follow targets through a random city
18. [perception.md](perception.md): from detector boxes to bearings and tracks
