**Table B6. Full-scale gap by game situation**, log loss × 10⁻³ (95% interval including seed variation). The shares of states and the first three gaps are for the test period, seven maps pooled, with the selected set model compared with the selected aggregate model, the tuned XGBoost and the tuned MLP. The last column is the selected gap on the later matches, six maps pooled. This column and those against XGBoost and the MLP were computed after the holdout results were known. "CT +1" means that CT has one player more than T. Differences in equipment are in thousands of dollars (k) at freeze end. Equipment is unknown where a round other than a pistol round has no equipment record or has zero stored for both sides. The situations are those of version 1.0, apart from the treatment of these zeros and the row for two or more players alive after the plant, which version 1.1 added. In the first 15 s the loss of the tuned MLP minus that of the tuned XGBoost is {{g:C/breakdowns/test/breakdown/mlp-xgboost/Time since freeze end|0-15 s}} on the test period and {{g:C/breakdowns/holdout/breakdown/mlp-xgboost/Time since freeze end|0-15 s}} on the later matches. The upper end shown as 0.00 is {{p:C/breakdowns/test/breakdown/set-mlp/Time since freeze end|15-30 s/hi#3}} and thus above zero.

{{t:breakdown}}

**Table B7. States where the two selected ensembles of Table 8 differ**, test period: log loss of each ensemble on those states, their difference (× 10⁻³, 95% interval from the sampling of matches only) and the share of those states where the forecast of the set model is closer to the outcome. With the two sets of reshuffled MLP fits the ensembles differ by ten points or more in {{pc:C/mlp_order/repeated/test/selected_ensembles/disagreement/0.10/share}} and {{pc:C/mlp_order/second_draw/test/selected_ensembles/disagreement/0.10/share}} of the states.

{{t:disagreement}}

**Table B8. Later matches by map**: full-scale log loss of each model (mean of four seeds), and the selected gap at 100% and its change from 20% (× 10⁻³, 95% interval including seed variation). With the reshuffled MLP fits the interval at 100% also excludes zero on Anubis in both sets and on Nuke in the second, and, as with the reported fits, no map shows a detectable change.

{{t:holdout_by_map}}

**Table B9. Sensitivity of the selected gap to weighting and to data faults**, log loss × 10⁻³ (95% interval including seed variation), seven maps pooled on the test period and six on the later matches. The models are the reported ones in every row, and only the weights or the scored states change. The last 10 s are counted back from the last observation of the round, which takes out {{n:C/exclusions/last_10s_after_the_decision/after_a_defusal/removed_states}} of the {{n:C/exclusions/last_10s_after_the_decision/after_a_defusal/states}} states recorded after a defusal in the audited recordings of Section 3.3. All checks shown were computed after the holdout results were known, except the round weighting on the test period. The check of the last 10 s on the test period had been made earlier with a wrong rule, which version 1.2 corrected (Appendix D).

{{t:sensitivity}}

**Notes to Table B9.** With Mirage or with Nuke left out, which have no row here, the change on the later matches is {{g:C/contrasts/holdout/without_one_map/de_mirage/change}} and {{g:C/contrasts/holdout/without_one_map/de_nuke/change}}. Without the three copied recordings of Section 5.6 it is {{g:C/exclusions/holdout/exclusions/duplicate_copy/change#3}}, with a lower end so close to zero that resampling the matches once more could move it across.

**Table B10. Full-scale ensembles on the later matches**, six maps pooled: log loss, and differences between ensembles × 10⁻³ (95% interval from the sampling of matches only).

{{t:holdout_ensemble_families}}
