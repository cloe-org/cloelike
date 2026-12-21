# Photometric Likelihoods

These classes implement Gaussian likelihoods for Euclid photometric primary probes, covering both angular power spectra (Cls) and real-space two-point correlation functions (2PCF).

---

## Base

Shared by both Cls and 2PCF likelihoods.

### PhotoLikelihoodProtocol

::: cloelike.EuclidLikelihood_photo_base.PhotoLikelihoodProtocol
options:
show_source: true

### PhotoLikelihoodBase

::: cloelike.EuclidLikelihood_photo_base.PhotoLikelihoodBase
options:
show_source: true

**Weyl variant** — Used by Weyl-specific Cls likelihoods (note: no Weyl-specific 2PCF likelihoods have been implemented yet).:

### PhotoLikelihoodBase_Weyl

::: cloelike.EuclidLikelihood_photo_base_Weyl.PhotoLikelihoodBase_Weyl
options:
show_source: true

---

## Angular Power Spectra (Cls)

Classes from `cloelike.EuclidLikelihood_photo_Cls`.

**Mixins** — composable building blocks for Cls likelihoods:

### WLMixin

::: cloelike.EuclidLikelihood_photo_Cls.WLMixin
options:
show_source: true

### GCphMixin

::: cloelike.EuclidLikelihood_photo_Cls.GCphMixin
options:
show_source: true

### GGLMixin

::: cloelike.EuclidLikelihood_photo_Cls.GGLMixin
options:
show_source: true

### BNTMixin

::: cloelike.EuclidLikelihood_photo_Cls.BNTMixin
options:
show_source: true


**Concrete likelihoods:**

### EuclidLikelihood_WL

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_WL
options:
show_source: true

### EuclidLikelihood_GCph

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_GCph
options:
show_source: true

### EuclidLikelihood_GGL

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_GGL
options:
show_source: true

### EuclidLikelihood_3x2pt

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_3x2pt
options:
show_source: true

### EuclidLikelihood_2x2pt

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_2x2pt
options:
show_source: true

**BNT variants** — Cls likelihoods with B-mode Nulling Transform applied to shear blocks. Require a precomputed `data['BNT_matrix']`:

### EuclidLikelihood_WL_BNT

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_WL_BNT
options:
show_source: true

### EuclidLikelihood_GGL_BNT

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_GGL_BNT
options:
show_source: true

### EuclidLikelihood_3x2pt_BNT

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_3x2pt_BNT
options:
show_source: true

### EuclidLikelihood_2x2pt_BNT

::: cloelike.EuclidLikelihood_photo_Cls.EuclidLikelihood_2x2pt_BNT
options:
show_source: true

---

## Two-Point Correlation Functions (2PCF)

Classes from `cloelike.EuclidLikelihood_photo_2pcf`, computing likelihoods in real space (ξ₊, ξ₋, w, γₜ).

**Mixins** — composable building blocks for 2PCF likelihoods:

### WLMixin (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.WLMixin
options:
show_source: true

### GCphMixin (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.GCphMixin
options:
show_source: true

### GGLMixin (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.GGLMixin
options:
show_source: true

**Concrete likelihoods:**

### EuclidLikelihood_WL (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.EuclidLikelihood_WL
options:
show_source: true

### EuclidLikelihood_GCph (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.EuclidLikelihood_GCph
options:
show_source: true

### EuclidLikelihood_GGL (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.EuclidLikelihood_GGL
options:
show_source: true

### EuclidLikelihood_3x2pt (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.EuclidLikelihood_3x2pt
options:
show_source: true

### EuclidLikelihood_2x2pt (2PCF)

::: cloelike.EuclidLikelihood_photo_2pcf.EuclidLikelihood_2x2pt
options:
show_source: true

---

## COSEBIs

Classes from `cloelike.EuclidLikelihood_photo_COSEBIs`. The data are the `COSEBI` objects returned by `euclidlib.le3.twopcf_wl.cosebis`, with shape `(2, 2, n_modes)`; only the E-modes enter the likelihood. The angular range is set by the `w_ells` kernels, which must match the data `thmin`/`thmax`.

### WLCosebi

::: cloelike.EuclidLikelihood_photo_COSEBIs.WLCosebi
options:
show_source: true

### EuclidLikelihood_WLCosebi

::: cloelike.EuclidLikelihood_photo_COSEBIs.EuclidLikelihood_WLCosebi
options:
show_source: true

---

## Weyl Angular Power Spectra (Cls)

Classes from `cloelike.EuclidLikelihood_photo_Cls_Weyl`. Cls likelihoods for the Weyl-potential analysis, using the Weyl tracers and perturbations of cloelib. Require `settings['z_ini']` and `galaxy_bias_model='per_bin'`.

**Mixins** — composable building blocks for Weyl Cls likelihoods:

### GCphMixin_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.GCphMixin_Weyl
options:
show_source: true

### GGLMixin_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.GGLMixin_Weyl
options:
show_source: true

**Concrete Weyl likelihoods:**

### EuclidLikelihood_GCph_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.EuclidLikelihood_GCph_Weyl
options:
show_source: true

### EuclidLikelihood_GGL_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.EuclidLikelihood_GGL_Weyl
options:
show_source: true

### EuclidLikelihood_3x2pt_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.EuclidLikelihood_3x2pt_Weyl
options:
show_source: true

### EuclidLikelihood_2x2pt_Weyl

::: cloelike.EuclidLikelihood_photo_Cls_Weyl.EuclidLikelihood_2x2pt_Weyl
options:
show_source: true