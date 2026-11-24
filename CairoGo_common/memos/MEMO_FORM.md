# Memo form (save as memo.yaml and put it inside your I_<yourID>.zip)
```yaml
student_id: "20231234"
scenario: 4                  # last four digits of your ID, mod 6
slice: 1                     # (last four digits of your ID // 6) mod 4  - see below
e1: 0.77  # ILLUSTRATIVE, compute your own
e2: 0.99  # ILLUSTRATIVE, compute your own
e3: 0.12  # ILLUSTRATIVE, compute your own
flaw_code: F6                # choose ONE from the list below
flaw_explanation: "at least 15 words: why the claim fails and what you would check"
decision: reject             # reject | approve_with_conditions
conditions: []               # at least one if approve_with_conditions
confidence: 80               # 0-100
```
Flaw codes: F1 confounding/Simpson | F2 selection or missingness bias | F3 target leakage | F4 validation does not match deployment | F5 metric hides the cost that matters | F6 aggregate hides a failing subgroup | F7 scale-dependent method on unscaled features | F8 small sample/noise mistaken for signal.
**Your data slice.** Memos 0-4: before computing, keep only the rows of `trips` and `recent_labelled` whose `trip_id % 4 == slice` (your analyst sent you a quarter of the log). Memo 5 (reviews) uses all of `reviews_labelled`. Example: ID 20231234 -> last four digits 1234 -> scenario 1234 mod 6 = 4, slice (1234 // 6) mod 4 = 1.

Your numbers are recomputed from your team's pack and your slice. Argue with your team - but your form must be consistent: naming a flaw that invalidates the claim and then approving without conditions is inconsistent.
