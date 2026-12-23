# RQ1–RQ4 postprocessing for manuscript V2

Inputs below are relative to diabetes_readmission. The comparison uses Manuscript_V2_Audit_Revised.docx and results/P4_FINAL_AUDIT/FINAL_AUDIT_REPORT.md. All results are derived from saved outputs. No model fits or new experiments were performed.

## Reporting conventions

The aggregation unit is the seed-level cell. Each mean is an unweighted arithmetic mean across available seeds and each SD is a sample SD (denominator n−1). Blank SD means fewer than two observations. Seed identifiers 100–109 are present once per Main or Sensitivity stratum. RQ3 and RQ4 include the archived seed-100 Pilot as a separate descriptive stratum. RQ1 and RQ2 follow the Main and Sensitivity scope of the published V2 metrics. CSVs retain numeric means and SDs as separate fields for editing and rounding in Word.

## RQ1 Internal Test versus Common Test

Sources · Protocol_V2/results/metrics_by_run.csv and internal_vs_common_delta.csv. Scenario B provenance comes from results/P4_FINAL_AUDIT/scenario_B_audit/lineage_summary.csv.

For each selected-mapping cell, pair Internal and Common by cohort, seed, scenario and model. Compute Internal − Common separately for AUROC and AP before calculating mean and SD. AUROC measures pairwise ranking with half credit for ties. AP is the sum of precision weighted by successive increments in recall. All 160 calculated AUROC and AP pairs agreed with the archived delta file.

Results placement · Section 4.2 after Figure 4. Add the two test means and both paired deltas. The paired Common Test protocol contrasts in Table 3 address a different comparison.

Discussion addition · Internal and Common consist of different evaluation populations. Interpret differences descriptively. Main Scenario B retained 10,650–11,106 synthetic training rows per cell with Internal Test contributors, including 3,419–3,698 with a selected neighbor from Internal Test. The audit identified zero Common Test contributor hits. Scenario B is diagnostic for generation and assignment because the patient-level inner evaluation has cross-partition synthetic contributors.

## RQ2 Imbalance handling

Source · Protocol_V2/results/metrics_by_run.csv, selected=True and evaluation_level=common_test. Use C for training-only SMOTENC, C0 for class weighting and C00 for no adjustment. Other SMOTENC protocols have distinct split/resampling designs.

Brier = mean((probability − outcome)^2). Precision = TP/(TP+FP), Recall = TP/(TP+FN) and F1 = 2TP/(2TP+FP+FN), at the locked threshold 0.5. Confusion-count ratios were checked for all 160 cells. Precision remains blank when TP+FP=0 and is averaged only across defined seeds. The precision_defined_seeds and seeds columns give the denominator. AUROC and AP use the stored values defined above.

Results placement · Extend Table 2 and Table 4 with Precision (including defined seeds / total seeds) and F1. The Main LightGBM C0/C00 AUROC and AP reconcile to 0.6655/0.2184 and 0.6676/0.2227.

Discussion addition · C00 has slightly higher mean AUROC and AP than C0 in the tested Main LightGBM configurations. Report threshold-dependent metrics alongside ranking and Brier, qualifying Precision when evaluable seeds are sparse. For Main LightGBM C, Precision is defined in 2/10 seeds. Sensitivity comparisons cover C0 and C00 only. SMOTENC results for Sensitivity require runs outside the locked design and are unavailable.

## RQ3 Probability calibration

Sources · results/P4_FINAL_AUDIT/calibration_audit/raw_vs_selected.csv and results/Protocol_V2_Final_Delivery.zip, per-cell calibration_selection.csv.

The identity mapping is stored as none. Count one selected method per cell. All 172 method selections were checked against the minimum Validation Brier with archived tie_order. Compute paired selected Brier − raw Brier on each evaluation split. Negative values are improved, zero unchanged and positive worse. Not improved includes unchanged and worse.

Results placement · Section 4.3 adjacent to Figure 5. Show method counts and raw/selected/delta Brier by split. Main counts are 9 identity, 53 sigmoid, 50 isotonic and 8 intercept adjustment. Main Common Test shows mean delta −0.037827 with 105/120 improved. The fixed-threshold audit reproduces 100/120 with selected Recall under 1%, including 48 with zero Recall, 47 of which had no positive predictions. Every raw-probability cell found at least one true positive at 0.5.

Discussion addition · Validation Brier selects the mapping. Probability quality and the number of predictions crossing 0.5 address different properties. Discuss threshold choice separately, with any future threshold determined on development data.

## RQ4 Subgroup differences

Sources · results/P4_FINAL_AUDIT/fairness_audit/subgroups.csv and subgroup_gaps.csv. These data use Common Test and the selected mapping.

For each cohort, seed, protocol, model and attribute, recompute max − min across eligible groups. Within-group FPR = FP/(FP+TN). Within-group Recall and Brier use the definitions above. All 1,548 recomputed gaps agreed with the archived file. Eligible subgroup support is summed within each seed and summarized across seeds in patient, encounter, positive and negative counts. Extreme-group support follows the group recorded in the audit for that seed. The group seed counts use the stored tie representative. They do not count every group tied at an extreme. Audit totals agree with the manuscript (2,384 eligible of 3,188, with 804 excluded).

Results placement · Section 4.5 after Figures 6–8. Present Main gap summaries in Results and put detailed support and extrema, Sensitivity and Pilot in supplementary material.

Discussion addition · A small Recall or FPR gap can arise when predictions are rarely positive across all groups. Interpret metric gaps with group support, prevalence, eligibility and absolute metric levels. The tables support descriptive comparison across the tested protocols. A fairness inference would require a separate inferential analysis.
