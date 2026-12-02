# Federated Learning with Differential Privacy for Adversarial Robustness in IoT Cybersecurity

### Defending federated intrusion detection against GAN-based data poisoning on TON_IoT

![Topic](https://img.shields.io/badge/topic-Federated%20Learning-orange)
![Privacy](https://img.shields.io/badge/privacy-DP--SGD-green)
![Defence](https://img.shields.io/badge/defence-Trimmed%20Mean%20%7C%20Krum-blue)
![Attack](https://img.shields.io/badge/attack-GAN%20poisoning-red)
![Dataset](https://img.shields.io/badge/dataset-TON__IoT-lightgrey)
[![IJERT](https://img.shields.io/badge/IJERT-Vol.%2014%20Issue%2006-00629B)](https://www.ijert.org/federated-learning-with-differential-privacy-for-adversarial-robustness-in-iot-cybersecurity-for-defending-against-data-poisoning-attacks-ijertconv14is060160)
![Paper licence](https://img.shields.io/badge/paper-open%20access%20CC%20BY%204.0-brightgreen)


> Can federated IoT intrusion detection be private and robust to poisoning at the same time? This project combines client-side differential privacy (DP-SGD) with robust aggregation (Trimmed Mean, Krum) and stress-tests it with GAN-generated poisoning from **30% compromised clients** on TON_IoT. Poisoning reached **34.8%** attack success against undefended FL and **27.5%** with DP alone. DP plus Trimmed Mean cut it to **3.9%**, at a privacy cost of **ε ≈ 1.74** after 10 rounds and a utility cost of about four accuracy points.

**Published paper:** [Federated Learning with Differential Privacy for Adversarial Robustness in IoT Cybersecurity for Defending Against Data Poisoning Attacks](https://www.ijert.org/federated-learning-with-differential-privacy-for-adversarial-robustness-in-iot-cybersecurity-for-defending-against-data-poisoning-attacks-ijertconv14is060160) (open access, [PDF](https://www.ijert.org/research/IJERTCONV14IS060160.pdf))

DOI: [10.5281/zenodo.22892175](https://doi.org/10.5281/zenodo.22892175) · *International Journal of Engineering Research & Technology (IJERT)*, Vol. 14, Issue 06, ACSCON – 2026 conference issue, published 15 June 2026 · ISSN 2278-0181

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Reproducibility Notes](#reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** IoT devices produce large volumes of telemetry and network traffic that intrusion detection systems (IDS) can learn from, but centralising that data is impractical and creates privacy and single-point-of-failure risks. Federated learning (FL) keeps raw data on each device and shares only model updates. That openness is also an attack surface: compromised clients can submit poisoned updates to corrupt the global model. Differential privacy (DP) limits what the shared updates reveal about individual records, but the noise it adds can also hide the statistical signals that defences use to spot malicious updates.

**Research gap.** Privacy and poisoning robustness are mostly studied separately. How DP noise interacts with realistic, adaptive poisoning and with robust aggregation, under non-IID IoT data, is poorly understood.

**What this project does**

- Simulates a **federated IoT intrusion-detection system** in which each client is an IoT device training on its own partition of **TON_IoT**, split by device type to create non-IID data.
- Applies **client-side DP-SGD**: per-example gradient clipping to norm *C* followed by Gaussian noise with σ = *z*·*C*, with cumulative privacy tracked by a Rényi-style accountant.
- Simulates a **GAN-based poisoning attack** in which up to **30% of clients** (*f/K* = 0.30) submit stealthy poisoned samples or gradients.
- Compares **plain averaging**, **coordinate-wise Trimmed Mean** and **Krum** as server aggregation rules (results are reported for the averaging and Trimmed Mean configurations).
- Quantifies the **privacy–utility–robustness trade-off** using accuracy, recall, AUC-ROC, privacy budget (ε) and attack success rate (ASR), and derives design guidance for resource-constrained IoT deployments.

**Who it is for.** IoT and network-security researchers, practitioners deploying federated IDS on edge devices, and students studying privacy-preserving and adversarially robust machine learning.

**Tech stack.** Python is assumed; the paper does not name a deep-learning framework. The model is an MLP. See [Getting Started](#getting-started).

**Scope.** One dataset (TON_IoT), one poisoning fraction (30%), and one reported setting per defence configuration. The framework is described as a base for wider sweeps over ε, σ, aggregation rule and attacker share.

---

## Objectives

**Aim:** evaluate how client-level differential privacy and robust aggregation interact under GAN-based data poisoning in federated IoT intrusion detection, and provide practical guidance for private, attack-resilient deployments.

**Research questions**

1. Are privacy preservation and adversarial robustness mutually exclusive in federated IoT intrusion detection?
2. How much utility (accuracy, recall, AUC) does DP-SGD cost, and how fast does the privacy budget grow over training rounds?
3. Does combining DP with a robust aggregator such as Trimmed Mean reduce the success of GAN-generated poisoning, and at what extra utility cost?

**Contributions claimed by the paper**

1. A DP-FL framework that integrates DP-SGD, robust aggregation and adversarial simulation to study privacy and robustness together.
2. A GAN-based poisoning methodology that goes beyond label flipping to produce adaptive, stealthy poisoned updates.
3. An empirical evaluation on TON_IoT that quantifies the privacy–utility–robustness trade-off.
4. Practical design insights and recommendations for privacy-aware, attack-resilient FL in resource-constrained IoT environments.

---

## Data Sources

| Item | Detail |
|---|---|
| **Dataset** | TON_IoT: real telemetry, system logs and network traffic from heterogeneous IoT devices (Moustafa, *Sensors*, 2021) |
| **Source** | [UNSW Canberra TON_IoT datasets](https://research.unsw.edu.au/projects/toniot-datasets) |
| **Task** | Intrusion detection, evaluated with accuracy, precision, recall, F1 and AUC-ROC (the paper does not state the exact label set used) |
| **Partitioning** | By **device type**, to simulate non-IID client distributions |
| **Preprocessing** | Feature normalisation, label encoding, controlled adversarial injection |
| **Synthetic data** | GAN-generated poisoned samples or gradients, used because stealthy attack behaviours are under-represented in public datasets |

> The data are not redistributed here. Download TON_IoT from its source and follow its terms of use.

---

## Methodology

### Framework

Four coupled components, evaluated in a simulated federated environment:

1. **Federated learning environment.** Each simulated IoT device trains locally on a mutually exclusive partition of TON_IoT; the server only sees model updates.
2. **Differential privacy.** Gaussian noise is applied to client gradients after clipping.
3. **Robust aggregation.** The server aggregates noisy updates with Trimmed Mean or Krum to limit the influence of malicious clients.
4. **GAN-based adversarial simulation.** Poisoned samples or gradients are generated and injected into a subset of clients.

### One federated round

Following the order given in the paper's Section III-C:

```mermaid
flowchart LR
    A["1. Local training<br/>device-partitioned TON_IoT"] --> B["2. DP-SGD<br/>clip + Gaussian noise"]
    B --> C["3. Poison injection<br/>GAN-generated, 30% of clients"]
    C --> D["4. Robust aggregation<br/>Trimmed Mean (or Krum)"]
    D --> E["5. Evaluate global model<br/>accuracy, recall, AUC, ASR"]
    E -->|next round| A
```

The cycle repeats for a predefined number of rounds. The reported runs use **T = 11 rounds (0 to 10)**. Round 0 is treated as warm-up and excluded from summary statistics.

### Threat model

- *K* clients, each with a private dataset *D<sub>i</sub>*. The adversary controls up to *f* compromised clients (*f/K* = 0.30 in the experiments) and submits GAN-generated poisoned updates designed to stay stealthy under aggregation and DP noise.
- The server is **honest-but-curious** and aggregates with averaging, Trimmed Mean or Krum.

### Client-side DP-SGD

For each client and local minibatch *B*:

1. Compute per-example gradients and clip each to L2 norm *C*:  g̃ₓ = gₓ / max(1, ‖gₓ‖₂ / C)
2. Average the clipped gradients.
3. Add Gaussian noise: ĝ = ḡ + 𝒩(0, σ²I), with σ = z·C (*z* = noise multiplier).
4. Update locally with ĝ and send the update to the server.

Cumulative privacy loss over rounds is tracked with a **Rényi-style privacy accountant**, giving **ε ≈ 1.74 at round 10**. The (ε, δ)-DP definition and the Gaussian-mechanism bound used in the paper are

$$\Pr[\mathcal{M}(D)\in S] \le e^{\varepsilon}\Pr[\mathcal{M}(D')\in S] + \delta, \qquad \sigma \ge \frac{\Delta_2(f)\sqrt{2\ln(1.25/\delta)}}{\varepsilon}.$$

### Robust aggregation rules

**Coordinate-wise Trimmed Mean.** For each coordinate *j*, sort the *K* client values, discard the *b* smallest and *b* largest, and average the rest (requires 2*b* < *K*; trim ratio α = *b/K*):

$$\mathrm{TM}_j = \frac{1}{K-2b}\sum_{k=b+1}^{K-b} g_{(k),j}$$

**Krum.** Score each client update by the summed squared Euclidean distance to its *K − f − 2* nearest neighbours, and select the update with the lowest score:

$$\mathrm{score}(i)=\sum_{j\in S_i}\lVert g_i-g_j\rVert_2^2, \qquad i^\star=\arg\min_i \mathrm{score}(i)$$

Both rules are affected by DP noise, which inflates inter-client distances and coordinate variance. The paper therefore stresses **co-tuning** the clipping norm *C*, noise multiplier *z*, trim parameter *b* and Krum's *f*.

### Experimental design

- **Independent variables:** privacy budget (ε), noise scale (σ), aggregation strategy, share of malicious clients.
- **Dependent variables:** accuracy, recall, AUC-ROC, attack success rate.
- **Configurations reported:** standard FL, FL + DP, and FL + DP under GAN poisoning with Trimmed Mean.

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| **Accuracy** | Overall share of correct predictions on the global model |
| **Precision / Recall / F1** | Class-wise detection quality; recall shows how many attacks are caught |
| **AUC-ROC** | Threshold-independent discrimination |
| **Privacy budget (ε)** | Cumulative privacy loss tracked by the Rényi-style accountant |
| **Attack success rate (ASR)** | How often the GAN-based poisoning achieves its goal |
| **Statistical tests** | Paired *t*-test, Wilcoxon signed-rank test, Cohen's *d*, mean ± SD and 95% CI over rounds 1–10 |

---

## Results

All summary statistics use per-round values for **rounds 1–10** (round 0 excluded as warm-up).

### Utility

| Configuration | Accuracy (mean ± SD) | 95% CI | AUC (mean) |
|---|---|---|---|
| FL baseline (clean) | 0.9854 ± 0.0116 | not reported | 0.99833 |
| FL + DP | 0.9432 ± 0.0249 | 0.9254 – 0.9610 | ≈ 0.98994 |
| FL + DP + GAN poisoning + Trimmed Mean | 0.9457 ± 0.0236 | 0.92882 – 0.96252 | 0.98562 |

**End of training (round 10), FL + DP:** accuracy ≈ **0.9575**, AUC ≈ **0.9967**, recall ≈ 0.947 (single run).

### Privacy

Cumulative privacy loss grows with each round and reaches **ε ≈ 1.74 at round 10**, which the paper describes as a moderate privacy regime.

### Robustness (30% compromised clients)

| Defence configuration | Attack success rate (ASR) |
|---|---|
| FL (undefended) | **34.8%** |
| FL + DP | **27.5%** |
| FL + DP + Trimmed Mean | **3.9%** |

The absolute reduction from undefended FL to DP + Trimmed Mean is about **30.9 percentage points**.

<img width="887" height="666" alt="fig1_metrics_over_rounds" src="https://github.com/user-attachments/assets/f304f74c-7796-462d-b7c3-504af7a5b9b2" />

*Per-round accuracy, precision, recall, F1 and AUC for FL + DP + GAN poisoning + robust aggregation (paper Fig. 6). Metrics converge within about four rounds.*

<img width="744" height="361" alt="fig2_asr_by_defence" src="https://github.com/user-attachments/assets/2b140d16-b062-4471-81a6-cae4b9666660" />

*Attack success rate by defence configuration (paper Fig. 7).*

### Statistical comparison (paired per-round tests, rounds 1–10)

| Comparison | Paired *t*-test | Wilcoxon signed-rank | Effect size |
|---|---|---|---|
| Baseline vs FL + DP | *t* = 6.515, *p* = 1.10 × 10⁻⁴ | *p* = 0.00195 | Cohen's *d* ≈ 2.06 |
| FL + DP vs FL + DP + Trimmed Mean (under attack) | *t* = −1.769, *p* = 0.1107 (not significant) | stat = 1.0, *p* = 0.003906 | \|*d*\| ≈ 0.56 |

The paper reads the first row as a statistically significant utility cost of DP, and the second as a significant gain from the robust aggregator on the non-parametric test. See [Reproducibility Notes](#reproducibility-notes) for caveats on these tests.

---

## Key Insights

1. **Privacy and robustness are not mutually exclusive.** DP alone only modestly lowered attack success (34.8% to 27.5%); adding Trimmed Mean brought it to 3.9%. The layered defence did much more than either part alone.
2. **DP has a measurable but moderate utility cost.** Mean accuracy fell from 0.9854 to 0.9432, while AUC stayed high (about 0.99 on average, 0.9967 at round 10). Privacy noise reduced recall more than precision, so the classifier became more conservative.
3. **The robust aggregator was close to free in utility terms.** Accuracy with DP + Trimmed Mean under attack (0.9457) was in line with DP alone (0.9432).
4. **Privacy budget accumulates every round.** ε ≈ 1.74 after 10 rounds. Reporting ε per round, with the δ and accountant used, is needed to make privacy claims checkable.
5. **DP and robust aggregation interact.** DP noise makes benign updates look more different from one another, which blunts distance-based rules such as Krum and widens coordinate variance for Trimmed Mean. Hyperparameters (*C*, *z*, *b*, *f*) have to be tuned together, not one at a time.
6. **Convergence is fast.** Accuracy, recall and AUC plateau within about four rounds, which suits communication-limited IoT settings.

---

## Conclusion

In this setting, a federated IoT intrusion detector can keep its discriminative power (AUC around 0.99) under client-side differential privacy and still resist GAN-based poisoning from 30% of clients, provided DP is paired with a robust aggregator. DP costs a few accuracy points, the privacy budget is moderate (ε ≈ 1.74 over 10 rounds), and the combined defence cut attack success from 34.8% to 3.9%.

**Limitations (stated or evident in the paper)**

- Results come from one reported run per configuration, with one poisoning share (30%) and one dataset.
- Krum is described and discussed but no Krum results are reported, and there is no Trimmed-Mean-only ablation, so the 3.9% figure is for DP + Trimmed Mean together.
- Key setup values are not reported (number of clients, model architecture, GAN architecture, clipping norm, noise multiplier, δ, trim parameter).
- Per-round statistical tests are not tests across independent runs.

**Future work**

- Sweep ε / σ and the share of compromised clients, rather than a single setting.
- Add ablations (Trimmed Mean without DP, Krum, Multi-Krum, Median) and multiple seeds with confidence intervals.
- Test adaptive attackers that know the aggregation rule and the DP noise scale.
- Evaluate more IoT intrusion datasets and more severe non-IID splits.
- Measure communication and compute overhead on resource-constrained devices.

---

## Reproducibility Notes

Items to confirm against the code before relying on the numbers in this README.

1. **Baseline accuracy.** The abstract gives 0.997 for the clean baseline, but the body reports 0.9854 ± 0.0116 (mean over rounds 1–10). State which round or statistic the abstract's value refers to.
2. **AUC claims.** The abstract's "AUC > 0.996" and the conclusion's "AUC ≥ 0.99" match round-10 values. Averaged over rounds 1–10, AUC is ≈ 0.990 (FL + DP) and 0.986 (FL + DP + robust), and Fig. 6 shows AUC below 0.98 in the first rounds.
3. **ASR definition.** The paper does not define how attack success rate is computed (which samples, which target, which test set). Add the definition and the number of evaluation samples.
4. **Which run each number comes from.** Fig. 6 shows the FL + DP + GAN + robust run, while the text cites it for baseline and DP trajectories. The round-10 figures quoted for FL + DP resemble that plot. Say whether the FL + DP accuracy rows were measured with or without attack.
5. **Single run and per-round tests.** The tests pair per-round values from one run; consecutive rounds of the same run are correlated and the metrics plateau. Treat the *p*-values as descriptive and repeat over several seeds. The accuracy gap between FL + DP and FL + DP + Trimmed Mean is only about 0.0025, so the ASR drop, not the accuracy test, is the main evidence for the robust aggregator.
6. **Missing hyperparameters.** Record the number of clients *K*, clients per round, local epochs, batch size, optimiser and learning rate, MLP layers and units, clipping norm *C*, noise multiplier *z*, δ, accountant settings (sampling rate, steps), trim parameter *b*, Krum's *f*, GAN architecture and training schedule, and whether poisoning is data-level or gradient replacement.
7. **DP noise placement.** The pseudocode adds 𝒩(0, (zC)²I) to the *batch-mean* gradient. In standard DP-SGD the noise is added to the *sum* of clipped gradients and then divided by the batch size (noise on the mean has standard deviation zC/|B|). Confirm which form the code uses and that the accountant matches it.
8. **"Client-level" vs per-example DP.** Per-example clipping gives record-level protection. A client-level guarantee (as in DP-FedAvg) clips and noises whole client updates. State which one the reported ε refers to.
9. **Round order in the figures.** The paper's Figs. 3 and 4 show server aggregation before adversarial injection, while Section III-C describes injection before aggregation. This README follows the text.
10. **Random seeds.** Record the seeds used for partitioning, initialisation, DP noise and the GAN.

---
# Install dependencies
pip install -r requirements.txt
```

Core dependencies (adjust): `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `scipy` (for the paired tests), and a deep-learning framework of your choice (PyTorch or TensorFlow) plus a Rényi DP accountant.

**Data:** download TON_IoT from [UNSW Canberra](https://research.unsw.edu.au/projects/toniot-datasets), place it in `data/raw/`, and partition it by device type into client datasets.

**Illustrative building blocks** (NumPy; derived from the paper's Eqs. 4 to 6 and Fig. 5 pseudocode; set your own seeds and parameters):

```python
import numpy as np

def clip_and_noise(per_example_grads, C, z, rng):
    """Client-side DP-SGD step as in the paper's pseudocode (Fig. 5).
    Note: standard DP-SGD adds the noise to the SUM of clipped gradients and divides
    by the batch size; see Reproducibility Notes, item 7."""
    norms = np.linalg.norm(per_example_grads, axis=1, keepdims=True)
    clipped = per_example_grads / np.maximum(1.0, norms / C)
    g_batch = clipped.mean(axis=0)
    return g_batch + rng.normal(0.0, z * C, size=g_batch.shape)

def trimmed_mean(updates, b):
    """Coordinate-wise Trimmed Mean (Eq. 5). updates: (K, d); needs 2*b < K."""
    K = updates.shape[0]
    assert 2 * b < K
    s = np.sort(updates, axis=0)
    return s[b:K - b].mean(axis=0)

def krum(updates, f):
    """Krum (Eq. 6): pick the update closest to its K - f - 2 nearest neighbours."""
    K = updates.shape[0]
    assert K > f + 2
    d2 = ((updates[:, None, :] - updates[None, :, :]) ** 2).sum(-1)
    scores = [np.sort(np.delete(d2[i], i))[:K - f - 2].sum() for i in range(K)]
    return updates[int(np.argmin(scores))]
```

Quick sanity check: with 7 benign updates near +1 and 3 poisoned updates near −5, plain averaging is dragged to about −0.8, while `trimmed_mean(U, b=3)` and `krum(U, f=3)` return values near +1.

---

## Repository Structure

> Suggested layout. Adjust to match your repository.

```
<repo-name>/
├── data/
│   ├── raw/              # TON_IoT files (check the data terms before committing)
│   └── processed/        # Normalised, label-encoded, device-partitioned client data
├── src/
│   ├── clients/          # Local training and client-side DP-SGD
│   ├── attacks/          # GAN-based poisoning
│   ├── aggregation/      # Mean, Trimmed Mean, Krum
│   ├── privacy/          # Rényi accountant wrapper, ε tracking
│   └── evaluation/       # Metrics, ASR, statistical tests
├── configs/              # K, f/K, C, z, b, f, rounds, seeds
├── notebooks/            # Exploration and plotting
├── images/               # Figures used in this README
├── requirements.txt
└── README.md
```

---

## Key References

1. P. Kairouz et al., "Advances and open problems in federated learning," *Foundations and Trends in Machine Learning*, vol. 14, no. 1–2, pp. 1–210, 2021. [arXiv:1912.04977](https://arxiv.org/abs/1912.04977)
2. C. Dwork, "Differential privacy," in *Proc. ICALP*, Venice, Italy, 2006.
3. C. Xie, O. Koyejo and I. Gupta, "Differentially private poisoning attacks and defenses in federated learning," *IEEE Trans. Dependable and Secure Computing*, vol. 20, no. 4, pp. 2093–2107, 2023.
4. Y. Zhou, Y. Liu, T. Chen and L. Yang, "Federated learning for Internet of Things: Concepts, applications and challenges," *IEEE Internet of Things Journal*, vol. 8, no. 5, pp. 4035–4053, 2021.
5. H. Sikandar et al., "Threats, attacks and defences in federated learning for IoT systems," *J. Network and Computer Applications*, vol. 216, 103673, 2023.
6. P. Blanchard, E. M. El Mhamdi, R. Guerraoui and J. Stainer, "Machine learning with adversaries: Byzantine tolerant gradient descent" (Krum), NeurIPS 2017.
7. K. Pillutla, S. M. Kakade and Z. Harchaoui, "Robust aggregation for federated learning," [arXiv:1912.13445](https://arxiv.org/abs/1912.13445), 2019.
8. X. Cao et al., "FLTrust: Byzantine-robust federated learning via trust bootstrapping," NDSS 2021.
9. C. Fung, C. J. M. Yoon and I. Beschastnikh, "The limitations of federated learning in sybil settings" (FoolsGold), RAID 2020.
10. E. Bagdasaryan et al., "How to backdoor federated learning," AISTATS 2020.
11. R. C. Geyer, T. Klein and M. Nabi, "Differentially private federated learning: A client-level perspective," NIPS Workshop on Privacy Preserving Machine Learning, 2018.
12. H. B. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," AISTATS 2017.
13. N. Moustafa, "TON_IoT datasets: A new generation of real-time datasets for evaluating IoT cybersecurity solutions," *Sensors*, vol. 21, no. 19, 6568, 2021. [Dataset page](https://research.unsw.edu.au/projects/toniot-datasets)
14. L. Sun et al., "Robust federated learning against model poisoning attacks," *IEEE Internet of Things Journal*, vol. 9, no. 16, pp. 14590–14602, 2022.
15. Y. Wang et al., "Adversarially robust federated learning for IoT anomaly detection," *Computers & Security*, vol. 137, 103798, 2024.
16. L. Zhao et al., "Adversarial generation of stealthy model poisoning attacks in federated learning," *IEEE Trans. Information Forensics and Security*, vol. 18, pp. 2783–2795, 2023.
17. K. Zhang et al., "Adversarial defense in federated learning: Survey and outlook," *ACM Computing Surveys*, vol. 55, no. 12, pp. 1–38, 2022.

---

## Citation

If you use this work, please cite the paper:

```
B. A. Abiola, J. O. Ogunlola, O. V. Omolade, B. A. Alao-Olatunji, A. E. Adesola,
and S. O. Awodele, "Federated Learning with Differential Privacy for Adversarial
Robustness in IoT Cybersecurity for Defending Against Data Poisoning Attacks,"
Int. J. Eng. Res. Technol. (IJERT), vol. 14, no. 6, ACSCON – 2026, Jun. 2026,
doi: 10.5281/zenodo.22892175.
[Online]. Available: https://www.ijert.org/federated-learning-with-differential-privacy-for-adversarial-robustness-in-iot-cybersecurity-for-defending-against-data-poisoning-attacks-ijertconv14is060160
```

```bibtex
@article{abiola_fl_dp_iot_poisoning,
  author    = {Abiola, Babatunde Alexander and Ogunlola, John Olalere and Omolade, Opeyemi Victor and Alao-Olatunji, Blessing Alice and Adesola, Adedeji Edward and Awodele, Simon O.},
  title     = {{Federated Learning with Differential Privacy for Adversarial Robustness in IoT Cybersecurity for Defending Against Data Poisoning Attacks}},
  journal   = {International Journal of Engineering Research \& Technology (IJERT)},
  volume    = {14},
  number    = {6},
  year      = {2026},
  month     = jun,
  issn      = {2278-0181},
  doi       = {10.5281/zenodo.22892175},
  url       = {https://www.ijert.org/federated-learning-with-differential-privacy-for-adversarial-robustness-in-iot-cybersecurity-for-defending-against-data-poisoning-attacks-ijertconv14is060160},
  note      = {ACSCON -- 2026 conference issue}
}
```

---

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| Babatunde Alexander Abiola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0004-8193-440X](https://orcid.org/0009-0004-8193-440X) |
| John Olalere Ogunlola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Opeyemi Victor Omolade | Research and Doctoral College, University of Greater Manchester, UK | [0009-0007-6034-0778](https://orcid.org/0009-0007-6034-0778) |
| Blessing Alice Alao-Olatunji | Research and Doctoral College, University of Greater Manchester, UK | [0009-0005-5665-8164](https://orcid.org/0009-0005-5665-8164) |
| Adedeji Edward Adesola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0001-8666-8292](https://orcid.org/0009-0001-8666-8292) |
| Simon Olufikayo Awodele | Department of Computer Science, Babcock University, Ilishan-Remo, Nigeria | [0009-0004-5740-8979](https://orcid.org/0009-0004-5740-8979) |

**Contact:** open an issue on this repository.

---

## Acknowledgements

- The UNSW Canberra team for the TON_IoT datasets.
- The federated learning, differential privacy and Byzantine-robust aggregation research communities whose methods this work builds on.
- Research and Doctoral College, University of Greater Manchester.
