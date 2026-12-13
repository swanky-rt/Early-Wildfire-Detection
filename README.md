# Early Wildfire Smoke Detection: Can RL Learn When to Ring?

CS 682 (Neural Networks), UMass Amherst, Fall 2026.
Aarti Kumari, Vijitha Mittapalli, Ambica Reddy Sanugommula, Akshada Duche.

A wildfire camera has to decide, minute by minute, whether the smoke it sees is real. Ringing early saves time but risks alarms on clouds, fog and haze; waiting gathers evidence but loses minutes. This project builds a two-stage smoke detector on the PyroNear2025 benchmark and asks two questions:

- **RQ1.** Under identical settings, does a transformer verifier (DeiT-Small + LSTM) beat a CNN verifier (ResNet50 + LSTM)?
- **RQ2.** Does a learned alarm policy (reinforcement learning) ring earlier than rule-based and supervised alarm rules, without more false alarms?

All code is in Google Colab notebooks. This README explains the pipeline, which notebook does what, how to run it, and what we found.

---

## Contents

1. [Pipeline](#1-pipeline)
2. [Repository layout](#2-repository-layout)
3. [Data](#3-data)
4. [How to run](#4-how-to-run)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [Alarm rules and RL policies](#6-alarm-rules-and-rl-policies)
7. [Results](#7-results)
8. [Limitations](#8-limitations)
9. [Old notebook names](#9-old-notebook-names)
10. [References](#10-references)

---

## 1. Pipeline

```
video frame ──> YOLOv8s detector ──> top-5 smoke proposals per frame
                 (frozen, conf ≥ 0.01)          │
                                                v
                         crops from this frame and the 3 before it
                                                │
                     frozen backbone (ResNet50 or DeiT-Small) + LSTM verifier
                                                │
                                   frame score s_t (Eq. 2 in the report)
                                                │
                                                v
                          alarm rule: WAIT or RING at every frame
       (single frame, persistence, CUSUM, logistic regression, RL policies)
```

| Stage | What it does | Notebook folder |
|---|---|---|
| Detector | YOLOv8s trained on Pyro-SDIS, then run on every video frame with a low confidence threshold (0.01) so weak early smoke is kept | `02_detector` |
| Verifier | Each proposal is cropped across 4 frames, encoded by a frozen ResNet50 (2048-D) or DeiT-Small (384-D), and scored by a 1-layer LSTM (256 hidden). The frame score is the highest proposal score, averaged over 5 fold models | `03_verifiers` |
| Alarm rule | Reads the score sequence online and decides when to ring | `04` to `06` |
| Evaluation | Same scoring for every rule, paired bootstrap tests, figures and tables | `07_evaluation` |

---

## 2. Repository layout

The notebooks are numbered in the order they run. `archive/` keeps experiments that informed the work but are not in the final report.

```
notebooks/
├── 01_data/
│   └── 01_data_check.ipynb                  Download Pyro-SDIS, inspect PyroNear2025-V, build the video plan and splits
├── 02_detector/
│   └── 02_yolov8s_train_eval.ipynb          Train YOLOv8s (grid: 50/100 epochs x batch 32/64, seed 512), run it on all video frames
├── 03_verifiers/
│   ├── 03a_verifier_deit_small_lstm.ipynb   DeiT-Small + LSTM verifier, 5 camera folds, out-of-fold tune scores + test scores
│   └── 03b_verifier_resnet50_lstm.ipynb     ResNet50 + LSTM verifier, same notebook with BACKBONE = 'resnet50'
├── 04_alarm_baselines/
│   ├── 04a_persistence_2of3_yolo.ipynb      Fixed 2-of-3 persistence on YOLO scores
│   ├── 04b_persistence_2of3_resnet50.ipynb  Fixed 2-of-3 persistence on ResNet50 + LSTM scores
│   ├── 04c_persistence_2of3_deit_small.ipynb Fixed 2-of-3 persistence on DeiT-Small + LSTM scores
│   ├── 04d_kofm_cusum_ema.ipynb             Tuned k-of-n, CUSUM and EMA rules on all three score sources
│   └── 04e_logistic_regression.ipynb        Logistic regression on the same 10 features the RL policies see
├── 05_rl_score_based/
│   ├── 05a_reinforce.ipynb                  REINFORCE with a batch-mean baseline
│   ├── 05b_grpo.ipynb                       GRPO (group of 8 episodes per clip, clipped update)
│   ├── 05c_value_policy_fqi.ipynb           Fitted Q-iteration with gradient-boosted trees
│   └── 05d_early_reward_rl.ipynb            Early-reward variant (3λ penalty for early alarms, chosen on tune)
├── 06_rl_box_features/
│   └── 06_box_feature_rl.ipynb              Box-Feature RL (final policy) and LR on the same box features
├── 07_evaluation/
│   ├── 07a_compare_alarm_rules_paired_tests.ipynb  Step-by-step comparison, paired bootstrap tests, F1 and delays
│   ├── 07b_final_metrics_and_plots.ipynb    Final tune and test tables (the "team table") and report figures
│   └── 07c_rq2_box_rl_significance.ipynb    RQ2 test: Box-Feature RL vs 2-of-3 and LR, with Holm correction
├── 08_seed123_rerun/                        Whole pipeline re-run with seed 123 (robustness check)
│   ├── 08a_yolov8s_seed123.ipynb
│   ├── 08b_verifier_deit_small_seed123.ipynb
│   ├── 08c_verifier_resnet50_seed123.ipynb
│   ├── 08d_alarm_rules_yolo_seed123.ipynb
│   ├── 08e_alarm_rules_resnet50_seed123.ipynb
│   └── 08f_alarm_rules_deit_small_seed123.ipynb
└── archive/                                 Earlier prototypes and dropped ideas (see Section 9)
```

Every notebook starts with a markdown cell that explains what it does and why. Saved outputs (tables, plots) are kept, so you can read the results on GitHub without running anything.

---

## 3. Data

The data is **not** in this repository. Both datasets come from the PyroNear project; please follow their licenses.

| Dataset | Used for | Source |
|---|---|---|
| Pyro-SDIS (images with smoke boxes) | Training and validating YOLOv8s | Hugging Face: `pyronear/pyro-sdis` (loaded with `datasets.load_dataset`) |
| PyroNear2025-V (videos) | Verifier training, alarm rules, all reported results | `pyronear2025.zip`, see Lostanlen et al., arXiv:2402.05349 |

**Splits.** Videos are split by camera site so no camera appears in both tune and test.

| Split | Clips | Fire | Clear | Used for |
|---|---:|---:|---:|---|
| Tune | 332 | 280 | 52 | Training and choosing every setting, with 5 camera-grouped folds and out-of-fold scoring |
| Test | 151 | 116 | 35 | Run once, after every rule was frozen |

---

## 4. How to run

### Setup

1. Copy the notebooks to Google Drive, or open them in Colab directly from GitHub.
2. Create this folder in your Drive. Every notebook reads and writes under it:

   ```
   MyDrive/682-wildfire/
   ├── data/            put pyronear2025.zip here
   ├── splits/          video plan and split files (written by 01_data_check)
   ├── runs_v2/         YOLO training runs, detections, tune folds
   ├── runs_verifier/   verifier checkpoints, crop features and frame scores
   ├── runs_rl/         alarm-rule and RL outputs (one subfolder per method)
   └── runs_seed123/    outputs of the seed-123 rerun
   ```

   To use another location, change `ROOT` in the first cell, or set the environment variable `WF_ROOT` where the notebook supports it.
3. Use a **GPU runtime** for `02` and `03` (detector and verifiers). Everything from `04` on runs on CPU.

### Order

Run the folders in number order. Within a folder, the letters give the order. The later notebooks check that the files they need exist and stop with a clear message if they don't.

| Step | Notebooks | Produces |
|---|---|---|
| 1 | `01` | splits and video plan |
| 2 | `02` | YOLOv8s weights and per-frame detections (GPU) |
| 3 | `03a`, `03b` | out-of-fold tune scores and test scores per verifier (GPU) |
| 4 | `04a` to `04e` | baseline alarm rules |
| 5 | `05a` to `05d`, `06` | RL policies |
| 6 | `07a` to `07c` | final tables, figures and significance tests |

### The test set is protected

The alarm-rule notebooks have a `RUN_TEST` flag in their first cell. In this repository it is `True` in most of them, because the final test run has already been done and its outputs are saved. If you re-run the tuning, set it to `False` first, freeze the settings, and only then switch it back and run the test block once. The rule notebooks save the settings chosen on tune as JSON next to their outputs, and the RL test blocks check that these settings have not changed since tuning.

### Main libraries

PyTorch, torchvision, timm (DeiT-Small), Ultralytics (YOLOv8), scikit-learn, pandas, NumPy, SciPy, Matplotlib, Hugging Face `datasets`. See `requirements.txt`. Colab already has most of them.

---

## 5. Evaluation protocol

All rules are scored by the same function, so their numbers are directly comparable.

- **Fire caught (recall):** a fire clip with an alarm at or after 1 minute before the first labelled smoke frame.
- **False alarm:** a clear clip with any alarm, or a fire clip with an alarm more than 1 minute before the first labelled smoke frame. The false-alarm rate is over all 151 test clips (or 332 tune clips).
- **Delay:** minutes from the first labelled smoke frame to the first on-time alarm, over caught fires.
- **F1:** at clip level, with caught fires as true positives and false-alarm clips as false positives.
- **Operating point:** every learned rule picks its threshold or false-alarm penalty λ on tune as the value with the highest recall whose false-alarm rate stays within 16.9%, the rate of fixed 2-of-3 persistence on YOLO tune scores.
- **Warm-up:** the learned rules use 4 frames of score history, so none of them can ring in the first 4 frames of a clip.
- **Significance:** paired bootstrap on the test clips (5,000 resamples, fire and clear clips resampled separately, delay compared on fires both rules catch), Holm-corrected.
- **Seeds:** RL results are the mean over training seeds 42, 123 and 512. The detector and verifiers use pipeline seed 512; `08_seed123_rerun` repeats the pipeline with seed 123.

On this test set one missed fire moves recall by 0.86 points and one false alarm moves the false-alarm rate by 0.66 points, so small differences are not meaningful.

---

## 6. Alarm rules and RL policies

Each clip is one episode. At every frame the policy sees only the past and chooses WAIT or RING. The reward is a fixed, hand-designed function (no learned reward model):

| Outcome | Reward |
|---|---|
| Fire caught with delay d minutes | 1 − min(d, 15)/15 |
| False alarm (clear clip, or early alarm) | −λ |
| Missed fire | −1 |
| Clear clip, no alarm | 0 |

λ sets the price of a false alarm against a missed fire and is chosen on tune.

### Baselines (`04_alarm_baselines`)

| Rule | How it decides |
|---|---|
| Single frame | rings the first time the score crosses τ |
| Persistence | rings when k of the last n scores cross τ (fixed 2-of-3, or tuned k-of-n) |
| CUSUM | adds score − μ each frame, never below 0, and rings when the sum reaches h |
| Logistic regression | supervised classifier on the same 10 features as the score-based RL policies |

### Score-based RL (`05_rl_score_based`)

All four share one state: 10 features of the score history (current score, its 4 previous values, 5-frame mean, running maximum, mean of earlier scores, novelty, and the count of the last 3 scores above 0.5). An earlier version also saw the clip position; it was removed because it let the policy learn "too early in the clip" instead of "smoke is present".

| Policy | Learner | Key settings |
|---|---|---|
| REINFORCE | Monte Carlo policy gradient, batch-mean baseline | 2×32 tanh MLP (about 1.4k parameters), 600 updates of 256 clips |
| GRPO | group-relative return (R − group mean), clipped surrogate, no learned critic | G = 8 episodes per clip, ε = 0.2, no KL term, 300 updates of 64 clips |
| Value policy | fitted Q-iteration | histogram gradient-boosted trees, 20 rounds, rings when Q(ring) > Q(wait) |
| Early-reward RL | exact expected first-alarm reward, λ as an input | early alarms cost 3λ or λ (chosen on tune) |

### Box-Feature RL (`06_rl_box_features`), the final policy

The score-based policies only see one number per frame. Box-Feature RL sees the YOLO proposals themselves.

- **Per box (37-D):** the frozen backbone crop feature reduced by whitened PCA to 16-D, its change since 3 frames earlier (16-D), and 5 box values (confidence, position, size). PCA is fitted on training folds only.
- **Network (about 8.7k parameters):** shared box encoder (37 → 16) → attention pooling over the 5 boxes → frame vector with the 10 score-history features → causal convolution over the last 8 frames (first frame repeated at clip start, so the policy cannot count frames) → head with λ as input → P(ring).
- **Training:** maximizes the exact expected evaluation score (an alarm does not end the clip), with Adam, 200 steps of 32 clips, λ sampled from U[0, 4] per clip so one model covers the whole trade-off curve.
- **Control:** logistic regression on the same box features, to separate the effect of the richer state from the effect of RL.

---

## 7. Results

Held-out test set (151 clips). Recall and false alarms in %. RL rows are the mean of 3 training seeds.

| Alarm rule | ResNet50 + LSTM Recall | FA | F1 | DeiT-Small + LSTM Recall | FA | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Single frame | 88.8 | 31.1 | .774 | 90.5 | 32.5 | .778 |
| 2-of-3 persistence | 83.6 | 19.9 | .798 | 87.1 | 21.2 | .811 |
| Tuned k-of-n | 84.5 | 20.5 | .800 | 82.8 | 21.2 | .787 |
| CUSUM | 85.3 | 17.9 | .818 | 84.5 | 24.5 | .781 |
| Logistic regression | 76.7 | 11.9 | .798 | 87.1 | 19.9 | .818 |
| REINFORCE | 83.6 | 16.3 | .816 | 83.9 | 19.0 | .804 |
| GRPO | 83.0 | 17.2 | .808 | 83.9 | 20.3 | .798 |
| Value policy (FQI) | 78.4 | 13.7 | .799 | 83.9 | 17.4 | .812 |
| LR on box features | 81.0 | 14.6 | .810 | 87.1 | 19.9 | .818 |
| **Box-Feature RL** | **83.9** | 16.1 | **.819** | 86.5 | 19.6 | .816 |

### RQ1: transformer vs CNN verifier

At the same false-alarm rate on tune (16.9%), DeiT-Small catches 74.3% of fires against 69.7% for ResNet50. On test, with the alarm rule held fixed, DeiT catches more fires under 6 of 8 rules and rings earlier under 7 of 8, but it raises more false alarms under all 8. Neither verifier beats YOLO alone significantly on this test set.

### RQ2: learned vs rule-based alarms

- Any temporal rule cuts false alarms by 8 to 19 points compared with a single frame.
- With only score features, RL matches logistic regression: across 9 comparisons it wins once, trades off once and ties 7 times. The bottleneck is the state, not the learner.
- Penalizing early alarms more did not help.
- **Box-Feature RL on ResNet50** rings **1.6 min earlier than 2-of-3 persistence** (95% interval −3.0 to −0.4) and **1.0 min earlier than LR on the same box features** (−2.0 to −0.2), with no significant change in false alarms or recall. On DeiT-Small, no comparison is significant.

**Answer:** a learned alarm can ring earlier without more false alarms, but only for the CNN verifier and only once the policy sees box-level features.

---

## 8. Limitations

- One test set (116 fire, 35 clear clips) and one pipeline seed for the main results; the seed-123 rerun shows swings of up to about 8 recall points, as large as many rule-to-rule gaps.
- Box-Feature RL overfits more than LR on the same inputs (false-alarm gap between training and held-out clips of 7.8 vs 5.8 points on ResNet50, 6.9 vs 3.3 on DeiT-Small).
- On ResNet50, no λ for Box-Feature RL met the 16.9% tune limit; the rule fell back to the lowest false-alarm setting (17.2%).
- The score-based RL policies are trained on the first alarm, while evaluation counts every alarm frame.
- The learned rules cannot ring in the first 4 frames of a clip.
- Even the best temporal rule misses 13 to 17% of test fires; better smoke proposals are needed.

---

## 9. Old notebook names

The notebooks were renamed for this repository. Some markdown cells still mention the old names; this table maps them.

| New name | Old name |
|---|---|
| `01_data/01_data_check` | `01_data_check` |
| `02_detector/02_yolov8s_train_eval` | `08_yolov8s_paper_match_train_eval` |
| `03_verifiers/03a_verifier_deit_small_lstm` | `09_verifier_kfold_vit (new)` |
| `03_verifiers/03b_verifier_resnet50_lstm` | `10_verifier_kfold_resnet1` |
| `04_alarm_baselines/04a/b/c_persistence_2of3_*` | `11a/b/c_persistence_2of3_*` |
| `04_alarm_baselines/04d_kofm_cusum_ema` | `13_persistence_verifiers_v2` |
| `04_alarm_baselines/04e_logistic_regression` | `16b_lr_no_tnorm` |
| `05_rl_score_based/05a_reinforce` | `14(1)_rl_reinforce_no_tnorm` |
| `05_rl_score_based/05b_grpo` | `14_rl_grpo_no_tnorm` |
| `05_rl_score_based/05c_value_policy_fqi` | `15_rl_value_stopping_no_tnorm` |
| `05_rl_score_based/05d_early_reward_rl` | `21_rl_early_alarm_team_setup` |
| `06_rl_box_features/06_box_feature_rl` | `22_rl_box_features_team_setup` |
| `07_evaluation/07a_compare_alarm_rules_paired_tests` | `17_compare_alarm_rules (1)` |
| `07_evaluation/07b_final_metrics_and_plots` | `18_final_metrics_and_plots_with_Vanilla_tnorm` |
| `07_evaluation/07c_rq2_box_rl_significance` | `23_rq2_box_rl_vs_persistence_lr` |
| `08_seed123_rerun/08a_yolov8s_seed123` | `08_yolov8s_seed123` |
| `08_seed123_rerun/08b_verifier_deit_small_seed123` | `09_verifier_deit_seed123_yolo123` |
| `08_seed123_rerun/08c_verifier_resnet50_seed123` | `10_verifier_resnet_seed123_yolo123` |
| `08_seed123_rerun/08d_alarm_rules_yolo_seed123` | `20c_temporal_rules_yolo_seed123_fixedlam` |
| `08_seed123_rerun/08e_alarm_rules_resnet50_seed123` | `11_temporal_rules_resnet_seed123_full (1)` |
| `08_seed123_rerun/08f_alarm_rules_deit_small_seed123` | `20b_temporal_rules_deit_seed123_fixedlam` |

**Archive** (not in the report; kept for transparency):

| New name | Old name | What it was |
|---|---|---|
| `a01_testrl_first_prototype` | `TestRL` | first end-to-end prototype |
| `a02_drive_check_vit_lstm` | `Transformer(LSTM+Vit)` | Drive and data check |
| `a03` to `a05_rl_with_tnorm_*` | `12a/b/c_rl_*` | first RL policies, with the clip-position shortcut |
| `a06` to `a08_rl_constrained_yolo_*` | `12_rl_constrained_yolo_v2/v3/v4` | constrained RL variants on YOLO |
| `a09` to `a11_lr_with_tnorm_*` | `13_*_logistic_regression_complete` | first LR, with clip position |
| `a12_final_metrics_and_plots_older` | `18_final_metrics_and_plots` | earlier version of 07b |
| `a13`, `a14_early_alarm_rl_*` | `19_*`, `19b_*` | early-alarm RL on first-alarm scoring (moved to the team setup in 05d) |
| `a15`, `a16_cost_aware_verifier_rl_*` | `20_*`, `20b_rl_cost_aware_verifier` | RL that decides when to call the verifier; dropped (negative result) |
| `a17_alarm_rules_deit_seed123_first_run` | `20_temporal_rules_deit_seed123` | superseded by 08f |
| `a18_alarm_rules_yolo_seed123_fast_unrun` | `20c_..._fixedlam_fast` | faster copy of 08d, never run |

---

## 10. References

- M. Lostanlen et al. Constructing a real-world benchmark for early wildfire detection with the new PyroNear2025 dataset. arXiv:2402.05349, 2025.
- G. Jocher, A. Chaurasia, J. Qiu. Ultralytics YOLOv8. github.com/ultralytics/ultralytics, 2023.
- K. He et al. Deep residual learning for image recognition. CVPR 2016.
- H. Touvron et al. Training data-efficient image transformers and distillation through attention. ICML 2021.
- S. Hochreiter, J. Schmidhuber. Long short-term memory. Neural Computation, 1997.
- R. J. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 1992.
- Z. Shao et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). arXiv:2402.03300, 2024.
- D. Ernst, P. Geurts, L. Wehenkel. Tree-based batch mode reinforcement learning (fitted Q-iteration). JMLR, 2005.
