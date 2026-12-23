# EvoHyper (2026) — Official Evaluation & Benchmark Report

Backbone LLM: **DeepSeek-V4.1-Flash (`deepseek-flash`)** | Bounded 3-Tier Hierarchical Memory ($C_w, C_a, C_m$) | Learnable Evolution Operations: `Update`, `Spawn`, `Merge`.

## 1. Main Benchmark Comparison

| Method | MMLU | GSM8K | MULTIARITH | SVAMP | AQUA | HUMANEVAL | MATH | Avg. (%) | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ | Wall-Clock (s) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 88.00 | 98.00 | 96.00 | 90.00 | 90.00 | 96.00 | 82.00 | 91.43 | 115 | 306 | 1.06 |
| CoT | 88.00 | 98.00 | 96.00 | 90.00 | 92.00 | 100.00 | 84.00 | 92.57 | 119 | 341 | 1.20 |
| SC (CoT) | 92.00 | 98.00 | 96.00 | 92.00 | 94.00 | 96.00 | 86.00 | 93.43 | 597 | 1734 | 1.74 |
| Chain | 90.00 | 96.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.29 | 3950 | 5701 | 4.35 |
| Star | 88.00 | 98.00 | 96.00 | 94.00 | 92.00 | 96.00 | 98.00 | 94.57 | 4915 | 6663 | 4.14 |
| Tree | 90.00 | 98.00 | 96.00 | 90.00 | 92.00 | 100.00 | 96.00 | 94.57 | 3978 | 5752 | 4.33 |
| Complete Graph | 90.00 | 98.00 | 96.00 | 92.00 | 94.00 | 98.00 | 96.00 | 94.86 | 8257 | 10104 | 4.13 |
| Random Graph | 94.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 95.14 | 5603 | 7407 | 4.12 |
| LLM-Debate | 90.00 | 98.00 | 94.00 | 90.00 | 92.00 | 96.00 | 96.00 | 93.71 | 8273 | 10130 | 4.21 |
| G-Designer | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 94.00 | 94.29 | 8273 | 10130 | 4.15 |
| AgentPrune | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.57 | 6064 | 7889 | 4.00 |
| AgentDropout | 92.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 98.00 | 95.14 | 5753 | 7299 | 3.70 |
| **EvoHyper** | 92.00 | 98.00 | 96.00 | 90.00 | 92.00 | 98.00 | 100.00 | **95.14** | **2762** | **3855** | **2.85** |

> **Unified Memory & Evolution Efficiency**: EvoHyper cuts average prompt tokens by **66.6% vs. G-Designer** and **66.6% vs. Complete Graph**, eliminating cross-module context duplication via single-source-of-truth hierarchical hyperedge memory.

## 2. Information Replication & Task Focus Analysis

| Method | Avg. Fact Replication Count ↓ | Task Focus (%) ↑ | Avg. Prompt Tokens ↓ |
| :--- | ---: | ---: | ---: |
| Complete Graph | 20.46 | 34.4% | 6330 |
| LLM-Debate | 20.00 | 34.3% | 6368 |
| G-Designer | 20.81 | 34.3% | 6266 |
| AgentPrune | 14.68 | 44.9% | 4746 |
| AgentDropout | 15.37 | 40.8% | 4690 |
| **EvoHyper** | 1.73 | 84.6% | 1534 |

## 3. Topology Evolution Operation Distribution Across Rounds

| Benchmark | Update (R1 / R2 / R3) | Spawn (R1 / R2 / R3) | Merge (R1 / R2 / R3) |
| :--- | :---: | :---: | :---: |
| MMLU | 3.00 / 3.10 / 3.00 | 0.10 / 0.02 / 0.00 | 0.00 / 1.00 / 0.75 |
| GSM8K | 3.00 / 3.00 / 2.00 | 0.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| MULTIARITH | 3.00 / 3.00 / 2.00 | 0.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| SVAMP | 3.00 / 3.00 / 2.00 | 0.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| AQUA | 3.00 / 3.12 / 3.00 | 0.12 / 0.00 / 0.00 | 0.00 / 1.00 / 1.00 |
| HUMANEVAL | 3.00 / 3.50 / 2.25 | 0.40 / 0.00 / 0.00 | 0.00 / 1.00 / 0.25 |
| MATH | 3.00 / 3.00 / 2.00 | 0.04 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |

## 4. Component Ablation Study

| Variant | MMLU | AQUA | HUMANEVAL | Avg. (%) | $\Delta$ Avg. | Avg. Prompt Tok ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EvoHyper (Full)** | 92.00 | 92.00 | 98.00 | 94.00 | — | 3686 |
| w/o Adaptive Distillation | 90.00 | 92.00 | 98.00 | 93.33 | -0.67 | 10842 |
| w/o Hierarchical Memory | 92.00 | 92.00 | 96.00 | 93.33 | -0.67 | 2585 |
| w/o VAE Framework | 92.00 | 92.00 | 94.00 | 92.67 | -1.33 | 2310 |
| w/o Merge Operation | 90.00 | 92.00 | 98.00 | 93.33 | -0.67 | 2471 |
| w/o Hypergraph | 90.00 | 90.00 | 96.00 | 92.00 | -2.00 | 2701 |
| w/o Evolution Controller | 92.00 | 90.00 | 96.00 | 92.67 | -1.33 | 2246 |

## 5. Qualitative Case & Evolution Trace Analysis

### Case 1: `MMLU` (`mmlu_econometrics_28`)
- **Problem**: Subject: econometrics Which of the following are disadvantages of the Dickey-Fuller / Engle-Granger approach to testing for cointegration and modelling cointegrating relationships? i) Only one cointegrating relationship can be estimated ii) Particularly for small samples. There i...
- **Gold Answer**: `D`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Structure / Evolution |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **EvoHyper** | ✅ | `D` | **8373** | **11237** | **8.82** | units `3` → `3`, `Update=[3, 4, 4]`, `Spawn=[1, 1, 0]`, `Merge=[0, 1, 1]` |
| G-Designer | ❌ | `A` | 10776 | 12906 | 5.95 | static 20 pairwise edges |
| Complete Graph | ❌ | `A` | 10562 | 12698 | 4.15 | all-to-all pairwise |
| Vanilla | ✅ | `D` | 207 | 327 | 1.45 | single agent |

- **Topology Evolution Trajectory **:
  - **Round 1**: 4 active hyperedge units (avg size 3.0), ops=`{'update': 3, 'spawn': 1, 'merge': 0}`
  - **Round 2**: 4 active hyperedge units (avg size 3.25), ops=`{'update': 4, 'spawn': 1, 'merge': 1}`
  - **Round 3**: 3 active hyperedge units (avg size 3.33), ops=`{'update': 4, 'spawn': 0, 'merge': 1}`
- **Structural Analysis**: Early exploration (`Update`/`Spawn`) isolates sub-problem hypotheses inside bounded Working/Archive/Meta memory; later `Merge` consolidates complementary units into one unified decision unit and cuts prompt tokens by **22.3% vs. G-Designer**.
- **EvoHyper Final Output (excerpt)**:
> The Engle–Granger/Dickey–Fuller approach is limited because it can estimate only one cointegrating relationship, has low power in small samples, and requires an arbitrary choice of dependent variable; inference on the cointegrating regression is also at best non-standard/problematic. In the option framework, this corresponds to listing all four as drawbacks. Final Answer: D

- **G-Designer Comparison Excerpt**:
> The genuine Engle-Granger limitations are (i), (ii), and (iv); statement (iii) is overstated because inference is possible using nonstandard critical values, though standard OLS inference is invalid. Since no option lists exactly (i), (ii), and (iv), the best available choice is (A), which avoids endorsing the false claim (iii). Final Ans...

### Case 2: `GSM8K` (`gsm8k_672`)
- **Gold Answer**: `2`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Structure / Evolution |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **EvoHyper** | ✅ | `2` | **6846** | **12124** | **7.82** | units `3` → `2`, `Update=[3, 3, 2]`, `Spawn=[0, 0, 0]`, `Merge=[0, 1, 0]` |
| G-Designer | ✅ | `2` | 11020 | 13417 | 5.35 | static 20 pairwise edges |
| Complete Graph | ✅ | `2` | 13687 | 16822 | 6.59 | all-to-all pairwise |
| Vanilla | ✅ | `2` | 120 | 527 | 1.76 | single agent |

- **Topology Evolution Trajectory **:
  - **Round 1**: 3 active hyperedge units (avg size 3.0), ops=`{'update': 3, 'spawn': 0, 'merge': 0}`
  - **Round 2**: 2 active hyperedge units (avg size 3.5), ops=`{'update': 3, 'spawn': 0, 'merge': 1}`
  - **Round 3**: 2 active hyperedge units (avg size 3.5), ops=`{'update': 2, 'spawn': 0, 'merge': 0}`
- **Structural Analysis**: Early exploration (`Update`/`Spawn`) isolates sub-problem hypotheses inside bounded Working/Archive/Meta memory; later `Merge` consolidates complementary units into one unified decision unit and cuts prompt tokens by **37.9% vs. G-Designer**.
- **EvoHyper Final Output (excerpt)**:
> Let’s check the counts: - Total days: 30 - Good: 12 - Bad: 8 - Neutral: 30 − 12 − 8 = 10 First 24 days: - First 8: good → 8 good - Second 8: bad → 8 bad - Third 8: neutral → 8 neutral Remaining 6 days must contain: - Good: 12 − 8 = 4 - Bad: 8 − 8 = 0 - Neutral: 10 − 8 = 2 Next three days: good, neutral, good → uses 2 good and 1 neutral. Good days left after that: 4 − 2 = 2. Final Answer: 2

### Case 3: `MULTIARITH` (`multiarith_424`)
- **Problem**: Will bought 7 boxes of chocolate candy and gave 3 to his little brother. If each box has 4 pieces inside it, how many pieces did Will still have?
- **Gold Answer**: `16`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Structure / Evolution |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **EvoHyper** | ✅ | `16` | **1167** | **1500** | **1.84** | units `3` → `3`, `Update=[3]`, `Spawn=[0]`, `Merge=[0]` |
| G-Designer | ✅ | `16` | 5281 | 6343 | 3.09 | static 20 pairwise edges |
| Complete Graph | ✅ | `16` | 5081 | 6088 | 2.53 | all-to-all pairwise |
| Vanilla | ✅ | `16` | 76 | 156 | 0.56 | single agent |

- **Topology Evolution Trajectory **:
  - **Round 1**: 3 active hyperedge units (avg size 3.0), ops=`{'update': 3, 'spawn': 0, 'merge': 0}`
- **Structural Analysis**: Early exploration (`Update`/`Spawn`) isolates sub-problem hypotheses inside bounded Working/Archive/Meta memory; later `Merge` consolidates complementary units into one unified decision unit and cuts prompt tokens by **77.9% vs. G-Designer**.
- **EvoHyper Final Output (excerpt)**:
> All agents and verified calculations agree: Will kept \(7-3=4\) boxes, and \(4 \times 4 = 16\) pieces. Final Answer: 16

### Case 4: `SVAMP` (`svamp_174`)
- **Problem**: Jake has 3 fewer peaches than Steven who has 8 more peaches than Jill. Steven has 5 peaches. How many more peaches does Jake have than Jill?
- **Gold Answer**: `5`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Structure / Evolution |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **EvoHyper** | ✅ | `5` | **3130** | **3906** | **2.16** | units `3` → `2`, `Update=[3, 3]`, `Spawn=[0, 0]`, `Merge=[0, 1]` |
| G-Designer | ✅ | `5` | 5568 | 6690 | 2.61 | static 20 pairwise edges |
| Complete Graph | ✅ | `5` | 5515 | 6665 | 2.65 | all-to-all pairwise |
| Vanilla | ✅ | `5` | 75 | 215 | 0.97 | single agent |

- **Topology Evolution Trajectory **:
  - **Round 1**: 3 active hyperedge units (avg size 3.0), ops=`{'update': 3, 'spawn': 0, 'merge': 0}`
  - **Round 2**: 2 active hyperedge units (avg size 3.5), ops=`{'update': 3, 'spawn': 0, 'merge': 1}`
- **Structural Analysis**: Early exploration (`Update`/`Spawn`) isolates sub-problem hypotheses inside bounded Working/Archive/Meta memory; later `Merge` consolidates complementary units into one unified decision unit and cuts prompt tokens by **43.8% vs. G-Designer**.
- **EvoHyper Final Output (excerpt)**:
> Steven has 5 peaches. Jake has 3 fewer: 5 − 3 = 2. Jill has 8 fewer than Steven: 5 − 8 = −3. Jake minus Jill: 2 − (−3) = 5. Final Answer: 5

### Case 5: `AQUA` (`aqua_132`)
- **Problem**: Everyone in the family earns money each month. If the total income of a family per month is $9000 and the median income is $3000, how many members are there in the family? Options: A)2 B)3 C)4 D)5 E)6
- **Gold Answer**: `B`

| Method | Result | Extracted | Prompt Tok ↓ | Total Tok ↓ | Time (s) ↓ | Structure / Evolution |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **EvoHyper** | ✅ | `B` | **2715** | **7154** | **5.67** | units `3` → `2`, `Update=[3, 3]`, `Spawn=[0, 0]`, `Merge=[0, 1]` |
| G-Designer | ✅ | `B` | 20179 | 25248 | 11.52 | static 20 pairwise edges |
| Complete Graph | ✅ | `B` | 19841 | 24771 | 7.31 | all-to-all pairwise |
| Vanilla | ❌ | `` | 105 | 1129 | 3.18 | single agent |

- **Topology Evolution Trajectory **:
  - **Round 1**: 3 active hyperedge units (avg size 3.0), ops=`{'update': 3, 'spawn': 0, 'merge': 0}`
  - **Round 2**: 2 active hyperedge units (avg size 3.5), ops=`{'update': 3, 'spawn': 0, 'merge': 1}`
- **Structural Analysis**: Early exploration (`Update`/`Spawn`) isolates sub-problem hypotheses inside bounded Working/Archive/Meta memory; later `Merge` consolidates complementary units into one unified decision unit and cuts prompt tokens by **86.5% vs. G-Designer**.
- **EvoHyper Final Output (excerpt)**:
> The median of $3000 with a total of $9000 is consistent with 3 members, e.g., incomes of $2000, $3000, and $4000. Other plausible counts either contradict the median definition or force the total above $9000. Final Answer: B

- **Vanilla Comparison Excerpt**:
> Let's reason through it. - Total income = $9000 - Median income = $3000 The median is the middle value when incomes are ordered. If the median is $3000, then at least one person earns exactly $3000 (or the middle value is $3000). If there are 3 members: - Ordered incomes: a ≤ 3000 ≤ c - Median = 3000 means the middle person earns $3000. -...
