# STAT 467 Multivariate Statistical Analysis — Weeks 1–8 Completed (Week 9 Planned)

- **Dataset:** Infrared Thermography Temperature, UCI Machine Learning Repository (ID 925)  
  <https://archive.ics.uci.edu/dataset/925/infrared+thermography+temperature+dataset>
- **Primary Clinical Paper:** Zhou, Y., Ghassemi, P., Chen, M., McBride, D., Casamento, J. P., Pfefer, T. J., & Wang, Q. (2020). *Clinical evaluation of fever-screening thermography: impact of consensus guidelines and facial measurement location.* Journal of Biomedical Optics, 25(9), 097002. DOI: `10.1117/1.JBO.25.9.097002`
- **Textbook Reference:** Johnson, R. A., & Wichern, D. W. (2007). *Applied Multivariate Statistical Analysis* (6th ed.). Pearson.

---

## 1. Repository Structure

| Folder | Syllabus Week | Core Methods | Key Outputs (`figures/`) |
|---|---|---|---|
| `week01_intro_data` | Week 1 | Data audit, cleaning, variable dictionary, EDA, fever threshold | `fig01`–`fig05`, `table_variable_overview.csv`, `data/updated_thermography_dataset.csv` |
| `week02_mean_cov_mvn` | Week 2 | $\bar{\mathbf{x}}, \mathbf{S}, \mathbf{R}$, eigen-structure, region selection, between/within region analysis, MVN contours & linear combinations | `fig01`, `fig01b`–`fig01d`, `fig02`–`fig03`, 5 CSV tables |
| `week03_mle_normality` | Week 3 | MVN MLE ($\hat{\boldsymbol{\mu}}, \hat{\boldsymbol{\Sigma}}$), Shapiro–Wilk, all-496-pairs bivariate screening, Henze–Zirkler, Mardia, $\chi^2$ Q–Q, Mahalanobis outliers vs fever | `fig01`–`fig05`, `table_all_pairs_bivariate.csv` |
| `week04_hotelling_t2` | Week 4 | One-sample Hotelling's $T^2$, Wilks' $\Lambda$ LRT, 95% confidence ellipses, Scheffé ($T^2$) vs Bonferroni simultaneous CIs | `fig01`–`fig03` |
| `week05_large_sample_paired_repeated` | Week 5 | Large-sample $\chi^2_p$ inference, paired left–right $T^2$, Bland–Altman oral mode comparison, repeated-measures contrast matrix $\mathbf{C}$ | `fig01`–`fig03` |
| `week06_two_pop_manova` | Week 6 | Box's M test, pooled vs unequal-covariance two-sample $T^2$ (Gender), one-way MANOVA by `Age_Group` ($\mathbf{W}, \mathbf{B}$, Wilks' $\Lambda$, Pillai's trace) | `fig01`–`fig02` |
| `week07_simultaneous_ci_mlr` | Week 7 | Bonferroni simultaneous CIs for MANOVA treatment effects, multivariate linear regression ($\hat{\mathbf{B}}, \hat{\boldsymbol{\Sigma}}$, SEs, VIFs) | `fig01`–`fig03`, 2 CSV tables |
| `week08_mlr_inference_checking` | Week 8 | Bartlett Wilks' $\Lambda$ LRT for predictor subsets & anatomical regions, multivariate residual diagnostics, 95% confidence & prediction ellipses | `fig01`, `fig01b`, `fig02`–`fig04`, `table_region_lrt.csv` |
| `week09_pca_factor_analysis` | Week 9 *(Planned)* | **Principal Components Analysis (PCA), Principal Components Regression (PCR), Factor Analysis & Rotation** *(placeholder folder — not yet implemented)* | *(empty)* |

`common/thermo.py` stores shared constants, cleaning logic, and exact implementations of Henze–Zirkler, Mardia, Mahalanobis distance, $\chi^2$ Q–Q plots, one-sample $T^2$, Box's M, confidence ellipses, and MANOVA $\mathbf{W}/\mathbf{B}$ matrices so every notebook operates on identical cleaned data.

---

## 2. Dataset & Variable Glossary

- **Sample size:** $n = 1020$ subjects (round-1 measurements; each row is an independent subject).
- **Variables:** 35 raw columns (**32 continuous** + **3 categorical**: `Gender`, `Age`, `Ethnicity`), plus **2 derived columns** (`Fever`, `Age_Group`) $\rightarrow$ **37 columns** in `data/updated_thermography_dataset.csv`.

| Group | Variables | Meaning |
|---|---|---|
| **Oral (targets)** | `aveOralM`, `aveOralF` | Oral thermometer (°C) in **Monitor** mode (clinical reference; `≥ 37.5 °C` = `Fever`) and **Fast** mode |
| **Environment** | `T_atm`, `Humidity`, `Distance`, `T_offset1` | Ambient room temperature (°C), relative humidity (%), subject-to-camera distance (m), blackbody calibration offset (°C) |
| **Right eye corner (7)** | `T_RC1`, `T_RC_Max1`, `T_RC_Dry1`, `T_RC_Wet1`, `RCC1`, `Max1R13_1`, `aveAllR13_1` | Right medial canthus (inner eye corner) ROI temperatures (°C): mean of hottest pixels, max, dry/wet sub-sites, corner, and 13-pixel circular max/average |
| **Left eye corner (7)** | `T_LC1`, `T_LC_Max1`, `T_LC_Dry1`, `T_LC_Wet1`, `LCC1`, `Max1L13_1`, `aveAllL13_1` | Left medial canthus ROI temperatures (°C), symmetric to right side |
| **Both eye corners (2)** | `canthiMax1`, `canthi4Max1` | Cross-side maximum and 4-hottest-pixel average across both inner eye corners (°C) |
| **Forehead (7)** | `T_FHCC1`, `T_FHRC1`, `T_FHLC1`, `T_FHBC1`, `T_FHTC1`, `T_FH_Max1`, `T_FHC_Max1` | Forehead centre, right, left, bottom, top, whole-forehead max, and centre-forehead max (°C) |
| **Whole face / mouth (3)** | `T_OR1`, `T_OR_Max1`, `T_Max1` | Mouth/oral skin ROI mean & max (`T_OR1`, `T_OR_Max1`), plus hottest pixel anywhere on the entire face (`T_Max1`) |
| **Demographics & derived** | `Gender`, `Age`, `Ethnicity`, `Age_Group`, `Fever` | Female ($606$) / Male ($414$); harmonised `Age_Group`: `18-20` ($534$), `21-30` ($432$), `31+` ($54$); `Fever`: `Normal` ($909$, 89.1%) vs `Fever` ($111$, 10.9%) |

### Why 5 Key Representatives (`KEY_TEMP_VARS`) Are Used in Matrix Inference
Across all 32 continuous variables, **39 variable pairs have $|r| \ge 0.95$**, giving the $32 \times 32$ correlation matrix a condition number of **$\approx 285{,}235$** (nearly singular, making $\mathbf{S}^{-1}$ and $|\mathbf{S}|$ numerically unstable). Choosing one anatomical representative per facial region plus the oral target:
$$\texttt{KEY\_TEMP\_VARS} = [\texttt{aveOralM},\ \texttt{T\_RC1},\ \texttt{T\_LC1},\ \texttt{T\_FHCC1},\ \texttt{T\_OR1}]$$
reduces the condition number to **$47.2$** while covering every distinct facial region and keeping right/left symmetry testable.

---

## 3. Executive Summary for Presentation (5 Research Questions & Answers)

1. **Is the human face thermally symmetric?**  
   *Statistically, slight directional asymmetries exist* ($T^2 = 306.82, p < 10^{-55}$ across 5 bilateral pairs), driven by the 13-pixel extended canthus average (`aveAllR13_1 − aveAllL13_1 = −0.123 °C`) and corner point (`RCC1 − LCC1 = +0.045 °C`). *Clinically, the primary canthus measurements (`T_RC1 − T_LC1 = +0.019 °C`) and forehead sides (`+0.002 °C`) differ by $< 0.02\text{ °C}$*, confirming practical bilateral symmetry.
2. **Do temperature profiles differ by Gender and Age Group?**  
   *Yes for both, and exclusively on facial skin rather than core oral temperature.* Males have warmer inner canthi (`+0.19 to +0.20 °C`) and foreheads (`+0.13 °C`) than females ($T^2_{\text{unequal}} = 54.28, p = 1.84 \times 10^{-10}$), while oral temperature does not differ (`p > 0.05`). Across age groups (MANOVA Wilks' $\Lambda = 0.9589, p = 5.96 \times 10^{-6}$), younger adults (`18–20`) have significantly warmer inner canthi (`+0.28 to +0.30 °C`) and foreheads (`+0.45 °C`) than `31+` adults, again with no difference in oral temperature.
3. **How is variation structured within vs between facial regions?**  
   *One dominant "overall warmth" factor explains **75.55%** of key-variable variance.* Across all 26 facial columns, **47.4%** of total sum of squares is overall between-subject warmth (76.8% of between-person variation), **26.7%** is fixed regional temperature offset (forehead averages `34.76 °C`, ~`0.70 °C` colder than eye corners at `35.46 °C` and ~`1.15 °C` colder than mouth/whole-face at `35.91 °C`), and **9.5%** is subject $\times$ region interaction. Within-region correlations (`0.87–1.00`) consistently exceed between-region correlations (`0.61–0.82`), with the **forehead** being the most decoupled region.
4. **How well does facial thermography predict oral temperature, and which regions matter?**  
   *Multivariate regression explains **$R^2 = 0.700$** of `aveOralM` and **$R^2 = 0.572$** of `aveOralF`.* Ambient room temperature (`T_atm`, negative slope $-0.058\text{ °C/°C}$, $p = 2.5 \times 10^{-14}$) is essential because warmer rooms raise skin temperature relative to core temperature, whereas `Humidity` ($p = 0.63$) and `Distance` ($p = 0.60$) are negligible. Among disjoint anatomical blocks, **Eye corners** explain the most variance alone ($1 - \Lambda = 0.639$), followed by **Mouth** ($0.600$) and **Forehead** ($0.480$); when added last, all three anatomical blocks contribute ($p < 10^{-13}$), with the forehead's contribution coming from **`T_FH_Max1`** rather than the fixed centre **`T_FHCC1`**.
5. **Are the data Multivariate Normal, and are Mahalanobis outliers the febrile subjects?**  
   *Formal MVN is rejected ($p < 10^{-180}$)* due to the physiological right tail of 111 febrile subjects (`aveOralM` skewness $= 1.98$, excess kurtosis $= 6.82$), justifying large-sample $\chi^2$ inference ($n = 1020$). Among the **26 multivariate outliers** ($d^2 > \chi^2_5(0.999) = 20.52$), **16 (61.5%) have fever** (5.6× the 10.9% base rate), while most mild fevers are *not* Mahalanobis outliers because uniform warming shifts subjects along the main axis $\mathbf{e}_1$ rather than perpendicular to the covariance ellipsoid.

---

## 4. Week-by-Week Detailed Findings & Presentation Notes

### Week 1 — Data Description, Cleaning & EDA (`week01_intro_data`)
- **Data cleaning (0 rows dropped, $n = 1020$ preserved):**
  - Stripped whitespace in `Gender`, `Age`, `Ethnicity`.
  - `Distance` had **2 missing values (`NaN`)** and **1 physically impossible outlier (`79.0 m`)**; all 3 were imputed with the valid median **`0.620 m`** (valid range `0.54–0.92 m`).
  - Harmonised overlapping raw `Age` categories (`21-25`, `26-30`, and `21-30` co-exist in raw UCI data!) into `Age_Group`: `18-20` ($n=534$), `21-30` ($n=432$), `31+` ($n=54$).
  - Defined clinical fever indicator `Fever`: `aveOralM ≥ 37.5 °C` ($111$ Fever [10.9%], $909$ Normal [89.1%]).
- **EDA highlights:**
  - `aveOralM` (mean `37.028 °C`, SD `0.510 °C`, skew `+1.98`) and `aveOralF` (mean `36.979 °C`, SD `0.386 °C`, skew `+1.56`) correlate at $r = 0.885$.
  - Single-variable correlations with `aveOralM`: `T_RC1` ($r = 0.77$), `T_OR1` ($r = 0.77$), `T_LC1` ($r = 0.75$), vs `T_FHCC1` ($r = 0.51$) — exposed forehead centre is much noisier.

### Week 2 — Mean Vector, Covariance, Eigen-Structure & Regional Analysis (`week02_mean_cov_mvn`)
- **Key 5-variable summary:**
  - $\bar{\mathbf{x}} = (37.028,\ 35.660,\ 35.641,\ 34.574,\ 35.806)'\text{ °C}$.
  - Total variance $\operatorname{tr}(\mathbf{S}) = 1.6242$ (`T_FHCC1` has the largest variance $0.4522$, reflecting environmental sensitivity; `aveOralM` has the smallest variance $0.2596$). Generalised variance $|\mathbf{S}| = 3.726 \times 10^{-5}$.
- **Eigen-structure of $\mathbf{S}$:**
  - Eigenvalues: $\lambda = [1.2271,\ 0.2201,\ 0.0895,\ 0.0631,\ 0.0244]$ $\rightarrow$ variance shares **`75.55%`, `13.55%`, `5.51%`, `3.89%`, `1.50%`**.
  - $\mathbf{e}_1 = (0.388, 0.469, 0.455, 0.491, 0.426)'$: all-positive **"overall body/facial warmth"** mode (75.6%).
  - $\mathbf{e}_2$: **forehead (`+0.822`) vs core/mouth (`−0.365`, `−0.419`) contrast** (13.6%).
  - $\mathbf{e}_5$: **right (`−0.717`) vs left (`+0.696`) eye-corner difference** (1.5% — tight bilateral coupling $r = 0.918$).
- **Representative variable selection (Section 3b):**
  - `T_RC1` ($r = 0.769$) and `T_LC1` ($r = 0.750$) virtually tie the best variable in their regions (`T_RC_Max1` $0.769$, `T_LC_Max1` $0.751$).
  - **Important presentation insight:** On the forehead, `T_FH_Max1` ($r = 0.642$) is substantially more informative than `T_FHCC1` ($r = 0.513$). `T_FHCC1` is kept as a fixed anatomical point, and Week 8 proves `T_FH_Max1` recovers the forehead's predictive signal.
- **Between-region vs within-region structure (Section 3c):**
  - Every region has higher mean within-region $r$ than between-region $r$ (e.g., Forehead within $= 0.870$ vs between $= 0.609$, gap $= 0.261$; Right eye corner within $= 0.928$ vs between $= 0.782$).
  - First canonical correlations $\rho_1^*$ show eye-corner and whole-face/mouth blocks share $\rho_1^* = 0.89\text{–}0.98$, while Forehead is more distinct ($\rho_1^* = 0.77\text{–}0.80$ with facial blocks, $0.68$ with Oral).
  - **5-way Sum-of-Squares Decomposition (26 facial variables):** Subject `47.38%`, Region level `26.74%`, Variable within region `11.56%`, Subject $\times$ Region `9.47%`, Subject $\times$ Variable noise `4.84%`.

### Week 3 — MLE, Normality Assessment & Fever Outliers (`week03_mle_normality`)
- **MLE:** $\hat{\boldsymbol{\Sigma}} = \frac{n-1}{n}\mathbf{S}$ differs from $\mathbf{S}$ by at most $4.43 \times 10^{-4}$; maximised log-likelihood $= -2033.32$.
- **Univariate & bivariate normality:**
  - All 5 key variables reject Shapiro–Wilk ($p \le 9.3 \times 10^{-13}$): 4 temperatures are right-skewed (`0.56` to `1.98`) by fever cases; `T_FHCC1` is slightly left-skewed (`−0.38`).
  - Across all $\binom{32}{2} = 496$ bivariate pairs, formal Henze–Zirkler rejects all 496 at $\alpha = 0.05$ (large $n = 1020$ + fever tail), while 28 pairs have 50%-contour coverage inside $[0.45, 0.55]$.
- **5-variable MVN & outliers:**
  - Henze–Zirkler $p = 2.98 \times 10^{-180}$, Mardia skewness $p = 5.87 \times 10^{-217}$, Mardia kurtosis $p = 2.66 \times 10^{-203}$; $\chi^2$ Q–Q correlation $r_Q = 0.951$ with $60.7\%$ inside the theoretical 50% contour (heavy tails + dense normothermic core).
  - Using cutoff $\chi^2_5(0.999) = 20.52$ flags **26 outliers**: **16 Fever + 10 Normal** (61.5% precision vs 10.9% prevalence).

### Week 4 — Hotelling's $T^2$, LRT & Confidence Regions (`week04_hotelling_t2`)
- **Oral mean vector vs healthy clinical benchmark $\boldsymbol{\mu}_0 = (36.8, 36.8)'$ (Mackowiak et al., 1992 *JAMA*):**
  - $T^2 = 226.163$, $F(2, 1018) = 112.970$, $p = 4.90 \times 10^{-45}$; Wilks' $\Lambda = \Lambda_{\text{LR}}^{2/n} = (1 + T^2/(n-1))^{-1} = 0.81837$.
  - Sample means (`37.028 °C`, `36.979 °C`) exceed `36.8 °C` even in afebrile subjects alone (`36.891 °C`, `36.889 °C`, $p = 6.3 \times 10^{-32}$).
  - Bonferroni 95% intervals (`±0.036 °C` on `aveOralM`) are tighter than Scheffé $T^2$ shadow intervals (`±0.039 °C`) because we only inspect the $p$ coordinate axes.
- **2D bilateral symmetry ellipse (`T_RC1 − T_LC1`, `aveAllR13_1 − aveAllL13_1`):**
  - $H_0: \boldsymbol{\delta} = \mathbf{0}$ rejected ($T^2 = 228.57, p = 1.84 \times 10^{-45}$), visually driven by `aveAllR13_1 − aveAllL13_1 = −0.123 °C` while `T_RC1 − T_LC1` sits near zero (`+0.019 °C`).

### Week 5 — Large-Sample Inference, Paired Comparisons & Repeated Measures (`week05_large_sample_paired_repeated`)
- **Why large-sample $\chi^2$ holds:** At $n = 1020, p = 5$, $\frac{p(n-1)}{n-p} F_{5, 1015}(0.95) = 11.158$ vs $\chi^2_5(0.95) = 11.070$ ($< 0.8\%$ difference), validating CLT-based inference despite Week 3 non-normality (J&W Sec. 5.5).
- **5-pair facial symmetry test:**
  - $T^2 = 306.82$, $\chi^2(5)\ p = 3.43 \times 10^{-64}$.
  - Large-sample 95% simultaneous CIs include $0$ for `T_RC1 − T_LC1` (`[-0.004, +0.042]`), `Max1R13_1 − Max1L13_1` (`[-0.041, +0.011]`), and `T_FHRC1 − T_FHLC1` (`[-0.032, +0.037]`), and exclude $0$ only for `aveAllR13_1 − aveAllL13_1` (`[-0.161, -0.085]`) and `RCC1 − LCC1` (`[+0.013, +0.077]`).
- **Bland–Altman discovery (Monitor vs Fast oral thermometer):**
  - Overall mean difference `aveOralM − aveOralF = +0.0492 °C` ($t = 6.38, p = 2.65 \times 10^{-10}$), **but the bias is strongly proportional to temperature ($r = 0.515$)**:
    - **Normal subjects ($n = 909$):** mean difference $= +0.0016\text{ °C}$ (essentially identical).
    - **Febrile subjects ($n = 111$):** mean difference $= +0.4391\text{ °C}$ (**fast mode under-reads fever by ~0.44 °C!**), justifying `aveOralM` as the clinical gold standard.
- **Repeated-measures test across 4 facial sites (`T_RC1`, `T_LC1`, `T_FHCC1`, `T_OR1`):**
  - $H_0: \mathbf{C}\boldsymbol{\mu} = \mathbf{0}$ massively rejected ($T^2 = 5118.69$, critical value $= 7.856$, $p \approx 0$): forehead centre is $> 1.0\text{ °C}$ colder than inner canthi (`T_LC1 − T_FHCC1 = +1.067 °C`) and `1.232 °C` colder than mouth (`T_FHCC1 − T_OR1 = −1.232 °C`), while right vs left canthus does not differ (`[-0.0004, +0.0386]`).

### Week 6 — Two-Sample Comparison (Gender) & One-Way MANOVA (Age) (`week06_two_pop_manova`)
- **Female ($n=606$) vs Male ($n=414$):**
  - Box's M rejects equal covariance matrices ($M = 100.37, \chi^2(15) = 99.82, p = 1.41 \times 10^{-14}$), so we report the **large-sample unequal-covariance test** (J&W Sec. 6.3): $T^2_u = 54.28$, $\chi^2(5)\ p = 1.84 \times 10^{-10}$ (pooled $T^2 = 53.92$ agrees closely).
  - Simultaneous 95% Bonferroni CIs (Female − Male): **Males are warmer** at `T_RC1` (`−0.197 °C`, `[-0.291, -0.103]`), `T_LC1` (`−0.190 °C`, `[-0.281, -0.099]`), and `T_FHCC1` (`−0.135 °C`, `[-0.247, -0.023]`), while **`aveOralM` (`−0.061 °C`, `[-0.150, +0.028]`) and `T_OR1` (`−0.084 °C`, `[-0.178, +0.011]`) show no significant sex difference** (physiological skin perfusion/thickness difference rather than core temperature difference).
- **One-way MANOVA across `Age_Group` (`18-20` [$534$], `21-30` [$432$], `31+` [$54$]):**
  - Manual $\mathbf{W}, \mathbf{B}$ gives Wilks' $\Lambda = 0.95893$, Bartlett $\chi^2(10) = 42.562, p = 5.96 \times 10^{-6}$ — verified identically against `statsmodels` (`Pillai's trace = 0.04128, F = 4.274, p = 6.0e-6`, preferred since Box's M $p = 3.42 \times 10^{-5}$).

### Week 7 — Simultaneous Treatment CIs & Multivariate Linear Regression (`week07_simultaneous_ci_mlr`)
- **Simultaneous 95% Bonferroni CIs for Age-Group differences ($m_{\text{comp}} = 15$ intervals, $t_{1017}(0.05/30) = 2.942$, J&W Sec. 6.5):**
  - `18-20 vs 21-30`: younger group warmer at `T_RC1` (`+0.115 °C`) and `T_LC1` (`+0.108 °C`).
  - `18-20 vs 31+`: younger group warmer at `T_RC1` (`+0.296 °C`), `T_LC1` (`+0.284 °C`), and `T_FHCC1` (`+0.454 °C`).
  - `21-30 vs 31+`: warmer at `T_FHCC1` (`+0.358 °C`).
  - **`aveOralM` and `T_OR1` show zero significant age differences in any pair** — age affects facial skin temperature (especially forehead), not core oral temperature.
- **Multivariate Linear Regression ($\mathbf{Y} = [\texttt{aveOralM}, \texttt{aveOralF}]$ on 4 facial + 3 external environment predictors):**
  - **$R^2 = 0.6996$** (`aveOralM`, residual SD $= \sqrt{0.0785} = 0.280\text{ °C}$) and **$R^2 = 0.5722$** (`aveOralF`).
  - Significant predictors for `aveOralM`: `T_OR1` ($\hat{\beta} = +0.385, t = 15.93$), `T_RC1` ($+0.290, t = 6.84$), `T_LC1` ($+0.178, t = 4.19$), and **`T_atm`** ($-0.058\text{ °C/°C}, t = -7.99$).
  - Non-significant predictors: `T_FHCC1` ($p = 0.62$), `Humidity` ($p = 0.83$), `Distance` ($p = 0.87$).
  - **Collinearity check:** `T_RC1` ($\text{VIF} = 7.14$) and `T_LC1` ($\text{VIF} = 6.83$) share variance ($r = 0.918$), explaining why `T_LC1` drops out individually for `aveOralF` ($p = 0.60$) while `T_RC1` stays strong; all other predictors have $\text{VIF} \in [1.04, 2.37]$.

### Week 8 — MLR Subset Inference, Anatomical Block LRTs & Diagnostics (`week08_mlr_inference_checking`)
- **Do environment variables matter jointly?**  
  Wilks' $\Lambda = 0.93604$, Bartlett $\chi^2(6) = 66.889, p = 1.77 \times 10^{-12}$ — driven entirely by **`T_atm`** (drop-one $\chi^2(2) = 62.61, p = 2.53 \times 10^{-14}$), whereas `Humidity` ($\chi^2 = 0.92, p = 0.63$) and `Distance` ($\chi^2 = 1.04, p = 0.60$) can be dropped.
- **Drop-one LRT ranking (single predictors, $\text{df}=2$):**  
  `T_OR1` ($\chi^2 = 261.76$) $>$ `T_atm` ($62.61$) $>$ `T_RC1` ($46.11$) $>$ `T_LC1` ($29.87$) $\gg$ `Distance` ($1.04$), `Humidity` ($0.92$), `T_FHCC1` ($0.29, p = 0.864$).
- **Anatomical Region Block LRTs (Section 1b — disjoint regions + environment):**
  - **Alone ($1 - \Lambda$):** **Eye corners (14 vars)** $= 0.6390$ $>$ **Mouth (2 vars)** $= 0.6004$ $>$ **Forehead (7 vars)** $= 0.4798$ (confirming ISO/TR 13154 superiority of inner canthi over forehead; whole-face max `T_Max1` alone reaches $0.725$).
  - **Added last:** All 3 disjoint anatomical regions add significant unique signal — Mouth ($\chi^2(4) = 241.92, p = 3.58 \times 10^{-51}$), Eye corners ($\chi^2(28) = 227.06, p = 4.66 \times 10^{-33}$), and Forehead ($\chi^2(14) = 94.66, p = 4.95 \times 10^{-14}$).
  - **Why Forehead block is significant when `T_FHCC1` was not:** Testing each forehead variable individually shows **`T_FH_Max1` ($\chi^2(2) = 46.78, p = 6.96 \times 10^{-11}$)** carries the forehead's predictive information, tying directly back to Week 2 Section 3b.
- **Residual diagnostics & prediction ellipses:**
  - Residuals of `aveOralM` and `aveOralF` remain strongly correlated ($r = 0.718$), proving **multivariate regression is required** for joint prediction ellipses (separate univariate regressions would ignore $r = 0.718$ and draw an axis-aligned box instead of the tilted ellipse in `fig04_confidence_prediction_ellipses.png`).
  - Residual Q–Q and $\chi^2$ plots show good linearity in the bulk with upper-tail heaviness ($r_Q = 0.944$, $60.4\%$ inside the theoretical 50% contour, matching `fig03_residual_multivariate.png`) from unmodelled high-fever variability.

---

### Week 9 — PCA, Principal Components Regression & Factor Analysis (`week09_pca_factor_analysis`) *(Planned / Not Yet Implemented)*
- Folder created as a placeholder for the remaining topic:
  - **Principal Components Analysis (PCA) & PCR:** full-face PCA on all 26 facial variables (scree plot, loadings, biplot) and regressing `aveOralM` / `aveOralF` on orthogonal PCs to address the collinearity seen in Weeks 2 and 7.
  - **Factor Analysis & Factor Rotation:** extracting latent regional factors (e.g., eye corners, forehead, mouth) with Varimax/Promax rotation to complement the regional structure from Week 2 §3b–3c.

---

## 5. Anticipated Q&A Points for Your Presentation

- **Q: "Since normality was rejected in Week 3, aren't your $T^2$, MANOVA, and MLR tests in Weeks 4–8 invalid?"**  
  **A:** No — with $n = 1020 \gg p = 5$, the multivariate Central Limit Theorem ensures $\sqrt{n}(\bar{\mathbf{X}} - \boldsymbol{\mu}) \xrightarrow{d} N_p(\mathbf{0}, \boldsymbol{\Sigma})$ and $T^2 \xrightarrow{d} \chi^2_p$ regardless of parent skewness (J&W Sec. 5.5). Week 5 explicitly verifies that exact $F$-based and asymptotic $\chi^2_p$ critical values differ by $< 0.8\%$. The one place where tail heaviness matters is **95% prediction ellipses for a single new individual** (Week 8 Sec. 3), where heavy tails mean empirical coverage should be interpreted cautiously.
- **Q: "Box's M rejected equal covariance matrices in Week 6. How did you handle that?"**  
  **A:** First, Box's M is famously hypersensitive to kurtosis/heavy tails at $n = 1020$ (J&W Sec. 6.6). Second, for Gender we used the **unequal-covariance large-sample $T^2_u$** ($\mathbf{S}_1/n_1 + \mathbf{S}_2/n_2$), and for Age MANOVA we verified that **Pillai's trace** (the most robust MANOVA statistic under covariance heterogeneity) gives the exact same $p = 6.0 \times 10^{-6}$ as Wilks' $\Lambda$.
- **Q: "Why does room temperature `T_atm` have a *negative* regression slope ($-0.058$) when predicting oral temperature?"**  
  **A:** It acts as an **ambient calibration adjustment**: for two people with the *same* measured facial skin temperature, the person standing in a *warmer* room has artificially warmed skin, so their true core oral temperature is slightly *lower* than someone showing that same warm skin in a cold room.

---

## 6. How to Run

### Run Locally (macOS / Linux / Windows)
1. Run the setup script once from the `stat467_weeks` folder:
   - macOS / Linux: `bash setup_kernel.sh` (automatically uses `uv` with Python 3.12 or the newest Python $\ge 3.10$ available)
   - Windows: double-click `setup_kernel.bat`
   This creates `.venv`, installs `requirements.txt`, and registers the Jupyter kernel **Python 3 (stat467)**.
2. Open any notebook in VS Code or Jupyter, select **Python 3 (stat467)** as the kernel (reload the window with `Cmd+Shift+P` $\rightarrow$ `Reload Window` if newly installed), and click **Run All**.

### Run in Google Colab
1. Upload the `stat467_weeks` folder to **MyDrive** (`MyDrive/stat467_weeks`).
2. Open **Week 1** first (`Runtime -> Run all`) to download and cache `data/thermography_raw.csv` from UCI and generate `data/updated_thermography_dataset.csv`. Weeks 2–8 reuse the cached file automatically.
