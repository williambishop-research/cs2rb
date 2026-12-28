## Appendix B. Complete results

**Table B1. Test log loss for every map, scale and model** (mean of four seeds ± seed SD). An asterisk marks the aggregate model and the set model selected on validation loss. The aggregate models use the 34 features and the tuned configurations.

{{t:all_models}}

**Table B2. Chosen configurations of the aggregate models**, selected on validation loss for each map and scale. Beside each configuration is the test loss with the features and settings of version 1.0 and that of the corrected model with the height features and the chosen configuration (means of four seeds). For XGBoost, "lr" is the learning rate and "mcw" the minimum child weight. For the MLP, the first entry gives the units of the two hidden layers and α is the L2 penalty.

{{t:settings}}

**Table B3. What the two corrections do to the aggregate models**, seven maps pooled, change in test log loss × 10⁻³ (95% interval including seed variation). Negative values are improvements. The row for the selected aggregate model includes changes of the selected family, all of them from the MLP to XGBoost. The last row is the difference between the two corrected models, and negative values favour XGBoost.

{{t:aggregate_changes}}

**Table B4. Effect of the height features by map**, change in full-scale test log loss × 10⁻³ at the settings of version 1.0 (95% interval including seed variation), beside the horizontal distance between the centres of the two bombsites in game units.

{{t:height_by_map}}

**Table B5. Selected set model minus selected aggregate model by map**, test log loss × 10⁻³ (95% interval including seed variation). With the reshuffled MLP fits no map shows a detectable change either, and {{x:maps_gap_excl_zero}} again have a full-scale interval below zero, joined by {{x:maps_only_in_second_draw}} in the second set.

{{t:per_map}}
