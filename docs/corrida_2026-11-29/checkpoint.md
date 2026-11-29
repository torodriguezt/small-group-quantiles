# Checkpoint of 20 December

**Verdict: NO-GO**

| criterion | result | threshold | met |
|---|---|---|---|
| real datasets with enough groups | 5 (airbnb, auimport, rossmann, vehicles, wages) | >= 5 | yes |
| 1. FAM within 1 point of the best method | 72/72 cells (100%) | >= 85% | yes |
| 2. FAM beats the best of BLUP, 2STEP and GPBoost by 2 points | 22/72 cells (31%) | >= 40% | no |
| 3. coverage of FAM by size | max deviation 0.014, 99% of cells within 0.01 | 90% within 0.01, none beyond 0.02 | yes |

Criterion 2 used GPBoost in 69 of 72 cells (those present in the black-box results); against BLUP and 2STEP alone it holds in 36/72 cells.

Cells where FAM is more than one point behind the best method:

none

If the criteria are not met, the fallback of the roadmap is a diagnosis paper (exact results, two-ends theorem, the hockey-stick fact and the calibration layer) for TMLR or UAI.

