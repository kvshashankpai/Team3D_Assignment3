# Video Demo Slide Outline

Target duration: about 6–7 minutes. Keep the narration focused on why each stage follows from the previous one. Figures are in `../images/` (index: `../images/README.md`).

| Segment | Suggested time | Visual / file | What to explain |
|---|---:|---|---|
| 1. Question and data | 0:00–0:40 | `fig01_workflow_diagram.png`, `fig02_eligibility_sankey.png` | The six-over checkpoint question; A1 dataset in `Dataset/`; how 1,243 matches become 1,194 eligible chase states. |
| 2. Iteration 1: raw state | 0:40–1:40 | `fig03_i1_ridgeline_powerplay.png`, `fig04_i1_state_heatmap.png`, `fig05_i1_clusters.png` | Scoring drifts over time; wickets separate outcomes but run quartile barely does; raw K-means clusters only span 30–75% success; raw logistic AUC 0.729. |
| 3. The inference | 1:40–2:20 | `fig06_i1_inference_target_vs_score.png` | Same score, different target → 80% vs 14% success. Only raw fields used. "The raw state omits the target." |
| 4. Feedback loop | 2:20–2:50 | `src/transformation.py`; open both CSVs | Show `iteration1_chase_states.csv` has no required-rate columns and `iteration2_chase_pressure.csv` has them; same 1,194 rows (`outputs/results/validation.md`). |
| 5. Iteration 2 | 2:50–4:10 | `fig07`–`fig11` | SPLOM; pressure heatmap tipping point; parallel coordinates (23–90% clusters); parallel sets showing regrouping; contour decision boundary. |
| 6. Evaluation and time check | 4:10–4:40 | `fig12_i2_roc_calibration.png`, `fig13_i2_era_small_multiples.png` | AUC 0.729 → 0.890, better calibration; the curve keeps its shape in every era, but its 50% point moves from 8.2 to 10.1 runs per over. |
| 6b. Additional views | 4:40–5:10 | `fig14_i1_chase_worms.png`, `fig15_i2_win_chance_maps.png`, `fig16_models_weights.png` | What a chase looks like over 20 overs; "50 for 1 is 83% vs 140, 60% vs 170, 33% vs 200"; the new model relies mostly on the required rate. |
| 6c. Over-by-over and seasons | 5:10-5:50 | `fig17_i2_decided_by_over.png`, `fig18_i2_win_chance_journeys.png`, `fig19_season_pressure_heatmap.png` | Knowing the target helps at every over; show one comeback (PBKS chasing 262) and one collapse; since 2023 almost half of chases need 10+ an over after six overs. |
| 6d. Unusual views | 5:50–6:30 | `fig20_chase_flow_field.png` | Flow field: arrows show where chases go next; above the yellow line they usually get harder. |
| 7. Limits and reproducibility | 6:30–6:50 | `run_all.py` | One-command rerun; observational data, no causal claim. |

The team must record and submit the actual video; this file is a recording guide.
