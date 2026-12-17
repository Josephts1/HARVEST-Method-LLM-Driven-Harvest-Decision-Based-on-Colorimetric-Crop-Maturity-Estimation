<div align="center">

# HARVEST

### LLM-Driven Harvest Decision Support Based on Colorimetric Crop Maturity Estimation Across Multiple Crops

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Segmentation](https://img.shields.io/badge/segmentation-SAM%203-2E7D32)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5%207B%2C%20offline-D32F2F)
![Status](https://img.shields.io/badge/manuscript-under%20review-9e9e9e)

**From one photo to the number of hours or days left until harvest, explained in plain language.**

<img src="media/hero.gif" width="100%" alt="A strawberry ripening next to its position on the ripening trajectory and its remaining ripening time">

</div>

A strawberry left out of the reference set, photographed until it ripens. From its first photo alone,
HARVEST forecasts 160 h of remaining ripening time. The first photo in which the fruit reaches the ripe
stage was taken at 152 h.

## Why HARVEST

- **Time instead of labels.** Classifiers answer *unripe* or *ripe*. HARVEST answers *how long until ripe*.
- **Stages from time, not from labels.** The ripening stages come from the color and capture time of the photos.
- **One method, several crops.** Strawberry and avocado share the same code and differ only in a config file.
- **Readable and offline.** A local LLM writes the recommendation from figures that are already computed.

## Contents

[How it works](#how-it-works) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[Use it on your photos](#use-it-on-your-photos) ·
[Repository structure](#repository-structure) ·
[Data](#data) ·
[Citation](#citation)

## How it works

<img src="media/overview.png" width="100%" alt="Overview of HARVEST, construction on the left and inference on the right">

> The overview comes from the manuscript under review, and the numbers printed inside it belong to that version.
> The values obtained with the data and configs of the repository are listed in [Results](#results).

| Block | Input | Output |
|---|---|---|
| **1. Segmentation** | Photo of a plant or of a single fruit | One mean color $`(a^*, b^*)`$ per fruit |
| **2. Ripening trajectory** | Colors and capture times of the reference photos | Ordered stages $`C_1, \dots, C_K`$ and the durations $`T_k`$ between them |
| **3. Harvest decision** | Remaining ripening time $`\tau`$ of every fruit in the batch | Harvest window and written recommendation |

### 1. Fruit segmentation

SAM 3 finds every fruit in a greenhouse photo from a short text prompt. Each fruit becomes one point, its mean
$`(a^*, b^*)`$ color in CIELAB. Lightness $`L^*`$ is left out, which reduces the effect of illumination.

<p align="center"><img src="media/segmentation.gif" width="75%" alt="SAM 3 segmenting 33 strawberries from a text prompt"></p>

<details>
<summary>Architecture of the segmentation block</summary>

<img src="media/segmentation_model.png" width="100%" alt="Architecture of the segmentation block based on SAM 3">

Photos of a single fruit on a white background, such as the avocado ones, skip SAM 3. A pixel is background when
its brightest channel exceeds $`\theta_w = 200`$ and its channel range stays below $`\theta_s = 30`$.

</details>

### 2. Ripening trajectory

#### 2.1 Density map

Photos of many fruits fill the chromatic plane. Colors that fruits hold for a long time collect more photos, so
ripening stages appear as peaks of the density.

<img src="media/density.gif" width="100%" alt="Points falling on the chromatic plane while the density surface grows">

<img src="media/density_map.png" width="100%" alt="Density maps of strawberry and avocado, top view and 3D">

#### 2.2 Bandwidth

The bandwidth $`h`$ sets how smooth the map is. A small value gives one peak per photo and a large value merges the
stages. Cross-validation picks the value that best predicts photos not used to build the map.

<img src="media/bandwidth.gif" width="100%" alt="Sweep of the bandwidth with the density map and the cross-validation curve">

<details>
<summary>Cross-validation curves of both crops</summary>

<img src="media/bandwidth.png" width="100%" alt="Cross-validation curves of strawberry and avocado">

</details>

#### 2.3 Chromatic stages

Around a peak the density surface curves downward in every direction, which happens where the largest Hessian
eigenvalue $`\lambda_{\max}`$ is negative. Every connected region with $`\lambda_{\max} < 0`$ is a candidate stage. The
threshold $`\eta`$ keeps the regions whose peak is high enough relative to the highest one.

**Strawberry**, from many candidates to $`K = 3`$ stages

<img src="media/eta_strawberry.gif" width="100%" alt="Strawberry regions switching off while the threshold grows, ending at three stages">

**Avocado**, from many candidates to $`K = 2`$ stages

<img src="media/eta_avocado.gif" width="100%" alt="Avocado regions switching off while the threshold grows, ending at two stages">

#### 2.4 Order and duration

Capture times put the stages in order. The median time of the photos inside each stage gives its position, and the
difference between consecutive medians gives the duration $`T_k`$.

<img src="media/order.gif" width="100%" alt="Photos added by capture time, with the median time of each stage">

#### 2.5 Remaining ripening time

A new fruit is projected onto the trajectory. The time left in its segment plus the duration of the following
segments is its remaining ripening time $`\tau`$. The same procedure works for avocado, in days.

<img src="media/avocado.gif" width="100%" alt="An avocado ripening over 18 days on its ripening trajectory">

Avocado left out of the reference set. The forecast from the first photo is 11 days, and the fruit reaches the ripe
stage 18 days later. It is one of the samples that ripened later than forecast, see [Validation](#validation).

<details>
<summary>Equations</summary>

Density map with a Gaussian kernel over the $`N`$ reference colors $`\mathbf{p}_i`$

```math
\hat{f}(\mathbf{x}) = \frac{1}{2\pi h^2 N} \sum_{i=1}^{N} \exp\left(-\frac{\lVert \mathbf{x} - \mathbf{p}_i \rVert^2}{2h^2}\right)
```

Concave regions and relative peak height, where $`\mathbf{H}`$ is the Hessian of $`\hat{f}`$ and $`p_j`$ is the peak density of region $`j`$

```math
\lambda_{\max}(\mathbf{H}) < 0, \qquad r_j = \frac{p_j}{\max_i p_i} \geq \eta
```

Duration between consecutive stages, where $`m_k`$ is the median capture time in stage $`k`$

```math
T_k = m_{k+1} - m_k
```

Progress along the closest segment $`k`$ and remaining ripening time of a fruit with color $`\mathbf{q}`$

```math
s = \frac{(\mathbf{q} - C_k) \cdot (C_{k+1} - C_k)}{\lVert C_{k+1} - C_k \rVert^2}, \qquad \tau(\mathbf{q}) = (1 - s)\,T_k + \sum_{i=k+1}^{K-1} T_i
```

The progress $`s`$ is limited to $`[0, 1]`$, except in the last segment, where $`s > 1`$ gives $`\tau < 0`$ for fruits past the last stage.

Fruits ripe at a candidate harvest time $`d`$ with a window of width $`W`$, and recommended time

```math
B(d) = \sum_i \mathbf{1}\left[\,|\tau_i - d| \leq W/2\,\right], \qquad d^\star = \arg\max_d B(d)
```

</details>

### 3. Harvest decision

#### 3.1 Harvest window

The 33 strawberries of the segmented photo are placed at their $`\tau`$. A window of width $`W`$, set by the producer, slides over
them and stops where it holds the most fruits.

<img src="media/window.gif" width="100%" alt="The harvest window sliding over the 33 strawberries and stopping at 132 h">

#### 3.2 Written recommendation

Every figure is computed first and written into the prompt. The LLM only drafts the text, on the local machine.

<img src="media/llm.gif" width="100%" alt="Recommendation written by Qwen2.5 from the computed figures">

> The wording can change slightly from one run to another. The figures are given to the model rather than generated
> by it, and the text should still be read before acting on it.

## Results

All values are obtained with `scripts/reproduce_results.py` from the files in `data/`.

### Settings and stages

| | Strawberry | Avocado |
|---|:---:|:---:|
| Reference photos | 1932 | 11723 |
| Reference samples | 27 | 946 |
| Bandwidth $`h^\star`$ | 2.185 | 0.778 |
| Threshold $`\eta`$ | 0.35 | 0.55 |
| Stages $`K`$ | **3** | **2** |
| Range of $`\eta`$ with the same $`K`$ | 0.350 to 0.361 | 0.542 to 0.584 |
| Durations $`T_k`$ | 36 h, 124 h | 11 d |
| Window width $`W`$, step | 33 h, 12 h | 3 d, 1 d |

| Crop | Stage | $`(a^*, b^*)`$ | $`r_j`$ | Photos | Median time | Interquartile range |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Strawberry | $`C_1`$ | (−11.09, 47.40) | 0.828 | 171 | 36 h | 15.5 to 74.0 h |
| | $`C_2`$ | (−9.00, 40.46) | 1.000 | 442 | 72 h | 34.2 to 114.8 h |
| | $`C_3`$ | (45.92, 25.91) | 0.361 | 69 | 196 h | 151.0 to 239.0 h |
| Avocado | $`C_1`$ | (−11.38, 22.19) | 0.584 | 932 | 3 d | 2 to 4 d |
| | $`C_2`$ | (3.91, 0.47) | 1.000 | 1880 | 14 d | 7 to 18 d |

### Validation

For fruits outside the reference set, the forecast made from the first photo is compared with the last photo.

| | Strawberry | Avocado |
|---|:---:|:---:|
| Samples | 7 | 10 |
| Mean absolute error | **55.4 h** | **4.2 d** |
| Mean error relative to the observed time | 27.0% | 38.9% |
| Recommended harvest time of the batch $`d^\star`$ | 132 h | 10 d |
| Harvest window | 116 to 148 h | 8 to 12 d |
| Fruits ripe at $`d^\star`$ | 5 of 7 | 10 of 10 |

Part of the error appears after ripening. Once a fruit is ripe its color stops changing and $`\tau`$ stays close to
zero, while the forecast keeps decreasing until the last photo.

<details>
<summary>Error of each sample</summary>

$`t_M - t_0`$ is the observed time between the first and the last photo, $`e_s`$ the distance in the chromatic plane and
$`e_t`$ the time error. A positive $`e_t`$ means that the fruit ripened later than forecast or was photographed after ripening.

| Strawberry | $`t_M - t_0`$ (h) | $`\tau(q_0)`$ (h) | $`\tau(q_M)`$ (h) | $`e_s`$ | $`e_t`$ (h) |
|---|---:|---:|---:|---:|---:|
| st1 | 122 | 122.9 | −4.4 | 2.86 | −5.3 |
| st9 | 204 | 133.5 | −12.6 | 5.90 | +58.0 |
| st23 | 173 | 122.8 | +9.4 | 4.47 | +59.6 |
| st51 | 251 | 145.7 | +2.3 | 4.24 | +107.6 |
| st58 | 213 | 160.0 | +5.0 | 4.17 | +58.0 |
| st64 | 218 | 160.0 | −9.6 | 6.40 | +48.4 |
| st68 | 173 | 126.7 | +4.5 | 4.05 | +50.8 |

| Avocado | $`t_M - t_0`$ (d) | $`\tau(q_0)`$ (d) | $`\tau(q_M)`$ (d) | $`e_s`$ | $`e_t`$ (d) |
|---|---:|---:|---:|---:|---:|
| ag32 | 7 | 11.0 | +0.7 | 8.06 | −3.3 |
| ag63 | 8 | 11.0 | +0.3 | 6.63 | −2.7 |
| ag71 | 8 | 11.0 | −0.5 | 8.97 | −3.5 |
| ag82 | 18 | 11.0 | −0.1 | 0.59 | +6.9 |
| ag143 | 17 | 11.0 | +1.0 | 2.88 | +7.0 |
| ag335 | 19 | 11.0 | −0.2 | 1.65 | +7.8 |
| ag778 | 8 | 11.0 | −0.6 | 8.65 | −3.6 |
| ag779 | 8 | 11.0 | −0.5 | 8.46 | −3.5 |
| ag780 | 8 | 9.0 | +1.6 | 4.04 | +0.6 |
| ag874 | 7 | 10.1 | −0.3 | 8.16 | −3.4 |

</details>

## Quick start

```bash
git clone https://github.com/Josephts1/HARVEST-Method-LLM-Driven-Harvest-Decision-Based-on-Colorimetric-Crop-Maturity-Estimation.git HARVEST
cd HARVEST
pip install -r requirements.txt
```

Reproduce the tables above. Neither images nor a GPU are needed.

```bash
python scripts/reproduce_results.py --crop strawberry
python scripts/reproduce_results.py --crop avocado
```

Add `--cv` to repeat the search of the bandwidth $`h^\star`$.

Estimate $`\tau`$ from a color in Python.

```python
from harvest import build_trajectory, load_config, load_points

cfg = load_config("strawberry")
points, times, _ = load_points("strawberry", "reference")
trajectory = build_trajectory(points, times, cfg["density"]["h_star"], cfg["stages"]["eta"])

tau, segment, progress, distance = trajectory.remaining_time((14.2, 33.7))
print(f"{tau:.0f} h until ripe")   # 71 h until ripe
```

## Use it on your photos

**Single fruits on a white background**

```bash
python scripts/infer.py --crop avocado --images a.jpg b.jpg c.jpg
```

**Whole plants**, with SAM 3. Request access and download `sam3.pt` from
[facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face, where access is approved manually. A GPU is
recommended.

```bash
python scripts/infer.py --crop strawberry --images plant.jpg --sam3 checkpoints/sam3.pt
```

**Written recommendation**, with [Ollama](https://ollama.com) running on the same machine.

```bash
ollama pull qwen2.5:7b
python scripts/infer.py --crop strawberry --images plant.jpg --sam3 checkpoints/sam3.pt --llm
```

**Another crop.** Name single-fruit photos with the sample and the capture time, for example `st12_h0034.jpg`. Copy a
file of `configs/`, extract the colors with `scripts/extract_points.py`, then choose $`h^\star`$ and $`\eta`$. Add
the name of the crop to the `--crop` choices of the scripts.

## Repository structure

```text
harvest/                 the method
  segmentation.py        fruit masks, SAM 3 and mean color
  density.py             density map and bandwidth selection
  stages.py              concave regions, threshold and temporal order
  trajectory.py          ripening trajectory and remaining ripening time
  window.py              harvest window and validation errors
  llm.py                 prompt and local LLM
configs/                 settings of each crop
data/                    colors, capture times and sample ids (.npy)
scripts/
  reproduce_results.py   tables of the Results section
  extract_points.py      colors of a folder of photos
  infer.py               new photos, from segmentation to recommendation
media/                   figures and animations, with the scripts that draw them
```

## Data

`data/<crop>/` holds three aligned arrays for the `reference` and `validation` sets.

| File | Shape | Content |
|---|:---:|---|
| `*_points.npy` | (N, 2) | Mean $`(a^*, b^*)`$ of each photo |
| `*_times.npy` | (N,) | Capture time, hours since the first photo for strawberry and storage day for avocado |
| `*_ids.npy` | (N,) | Fruit in each photo, with names local to the repository |

Avocado photos labeled as overripe in the original dataset were left out. The original photos are available from
their authors.

| Dataset | Link | License |
|---|---|---|
| The Growing Strawberries Dataset, Wen et al., 2023 | [4TU.ResearchData](https://doi.org/10.4121/e3b31ece-cc88-4638-be10-8ccdd4c5f2f7.v1) | CC BY-NC-ND 4.0 |
| 'Hass' Avocado Ripening Photographic Dataset, Xavier et al., 2024 | [Mendeley Data](https://doi.org/10.17632/3xd9n945v8.1) | CC BY 4.0 |

The strawberry and avocado photos shown in the figures and animations belong to the two datasets. They were cropped,
resized and separated from their background.

## Citation

The manuscript is under review. The reference will be completed after publication.

```bibtex
@unpublished{trigos2026harvest,
  title  = {{HARVEST}: {LLM}-Driven Harvest Decision Support Based on Colorimetric Crop Maturity
            Estimation Across Multiple Crops},
  author = {Trigos, Joseph and Gomez, Pablo and Barrios, Jose and Arguello, Henry and Garcia, Hans},
  note   = {Manuscript under review},
  year   = {2026}
}
```

## Acknowledgments

Supported by SENA and the Ministerio de Ciencia, Tecnología e Innovación of Colombia under Convenio 268-2025.
HARVEST builds on [SAM 3](https://huggingface.co/facebook/sam3),
[Ultralytics](https://docs.ultralytics.com/models/sam-3/), [Qwen2.5](https://ollama.com/library/qwen2.5:7b) and
[Ollama](https://ollama.com).
