# Architecture

![Architecture](../figures/architecture.svg)

The retained implementation is the closed Model 6 variant, `DynamicSimHydModelFiveDifferentiableClosedSnowaSrzSIMHYDSimple`, wrapped by `MultiInv_DynamicSimHydModelSix_Physical_ClosedSnowaSrzSIMHYDSimple`. See the [source](../ECHO_model/echo_model/rnn.py) and [process equations](../ECHO_model/echo_model/physics_equations.md).

The static encoder maps 35 CAMELS attributes to constrained component parameters, gamma routing parameters and component weights. The LSTM receives normalized precipitation, temperature, PET, snow fraction and repeated static attributes; the process model uses dynamic modifiers for selected parameters, including runoff partitioning, snowmelt and runoff-infiltration nonlinearity. The default four-component configuration routes each component separately and mixes them using learned softmax weights.

Daily physical forcings are precipitation, temperature, PET, and seasonal sine/cosine features. Rain–snow partitioning and melt feed interception, active root-zone access and evapotranspiration. Inaccessible water and root-zone overflow are split into surface runoff, interflow and recharge. A linear groundwater store produces baseflow. The process closure residual is precipitation minus interception evaporation, root-zone ET, unrouted discharge and the change in snow, meltwater, root-zone and groundwater stores. Routing is downstream of this residual calculation; its storage is not explicitly included in the process residual.

The training loop minimizes a combined RMSE objective (alpha = 0.25) plus auxiliary regularization; gradients propagate through the differentiable process simulation. The model does not explicitly include deep leakage or channel losses. The reported small nonzero closure residual is numerical/process diagnostic evidence, not a proof of exact conservation for every possible input.
