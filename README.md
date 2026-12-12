# CrossSite MedVision

Multi-site validation of computer-vision models on optical (dermoscopy) and radiologic (chest X-ray) images, with an in-browser demo.

**Live page and demo:** https://tahmidashraf.github.io/crosssite-medvision/

## Question

A model trained on medical images from some clinics is usually reported with a score from a random split of the same data. How well does it work at a clinic it has never seen, and can image preprocessing close the gap?

## Data

- **Dermoscopy (optical): HAM10000.** 10,015 images of 7,470 lesions from two institutions, the Medical University of Vienna (Austria) and a skin cancer practice in Queensland (Australia), recorded with four acquisition setups. The metadata names the setup for each image, which gives four sites: Queensland (Rosendahl), Vienna ViDIR modern, Vienna MoleMax and Vienna DIAS. Task: malignant (melanoma, basal cell carcinoma, actinic keratosis) against benign. Source: [Harvard Dataverse, doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), CC BY-NC 4.0.
- **Chest X-ray (radiologic): PneumoniaMNIST** at 128 px (5,856 paediatric images, official train/validation/test split), from [MedMNIST v2](https://medmnist.com/).

## Method

1. **Preprocessing.** Dermoscopy images are used raw, with Shades-of-Gray colour constancy (p = 6), and with DullRazor-style hair removal followed by colour constancy. Chest X-rays are used raw and with CLAHE.
2. **Model.** A frozen ImageNet MobileNetV3-Small gives a 576-d embedding per image, and a class-balanced L2 logistic regression is trained on it. The regularisation strength is chosen by lesion-grouped inner cross-validation on the training data only.
3. **Evaluation protocols (dermoscopy).**
   - *Random image split* (80/20, 5 seeds), which ignores that one lesion has several images.
   - *Lesion-grouped 5-fold cross-validation* over all sites pooled (5 seeds).
   - *Leave-one-site-out*: train on three sites, test on the unseen fourth.
4. **Uncertainty.** 95% bootstrap intervals (1,000 draws) resample whole lesions.

## Results

![Mean AUROC under three protocols](docs/assets/fig_protocols.png)

| Held-out site | Images | Malignant | Raw | Colour constancy | Hair removal + colour constancy |
|---|---:|---:|---:|---:|---:|
| Queensland (Rosendahl) | 2,259 | 933 | 0.638 (0.609–0.668) | 0.668 (0.639–0.696) | 0.692 (0.665–0.719) |
| Vienna (ViDIR modern) | 3,363 | 923 | 0.725 (0.700–0.750) | 0.717 (0.693–0.744) | 0.726 (0.702–0.752) |
| Vienna (MoleMax) | 3,954 | 26 | 0.712 (0.590–0.820) | 0.713 (0.582–0.832) | 0.689 (0.561–0.810) |
| Vienna (DIAS) | 439 | 72 | 0.803 (0.738–0.864) | 0.778 (0.707–0.845) | 0.714 (0.624–0.795) |
| **Mean over unseen sites** | | | **0.719** | **0.719** | **0.705** |

Unseen-site AUROC with 95% lesion-bootstrap intervals.

What the numbers show:

- **The drop at a new site is large.** With raw images, mean AUROC falls from 0.875 (lesion-grouped cross-validation) to 0.719 on unseen sites.
- **The pooled score partly measures the clinic.** The pooled AUROC of 0.875 is higher than the score within any single site (0.73–0.82), because the share of malignant lesions differs widely between sites (41 %, 27 %, 1 %, 16 %). A model that can tell where an image was taken is rewarded for it.
- **Lesion leakage mattered little here.** The random image split put images of about 723 lesions on both sides, yet scored only 0.882 against 0.875.
- **Preprocessing helps only the other institution.** For Queensland, unseen-site AUROC rose from 0.638 to 0.692 with hair removal and colour constancy. It fell for Vienna DIAS, so the mean over sites did not improve.
- **Chest X-ray.** Test AUROC was 0.970 (0.956–0.983) on raw images and 0.972 (0.959–0.982) with CLAHE, so CLAHE gave no measurable gain with this backbone.

![Per-site AUROC, seen versus unseen](docs/assets/fig_sites.png)

## Web platform

`docs/` is a five-page static site served by GitHub Pages. Both models (dermoscopy, trained on all four sites with colour constancy; chest X-ray, trained on the PneumoniaMNIST train and validation splits) are exported to ONNX (3.7 MB each) and run in the browser with ONNX Runtime Web, so no image is ever uploaded.

| Page | What it does |
|---|---|
| [Overview](https://tahmidashraf.github.io/crosssite-medvision/) | Five-scene animation built from real images and results (acquire, preprocess, learn, validate on the held-out site, explain), cycling through all four sites; headline numbers, pipeline |
| [Sample results](https://tahmidashraf.github.io/crosssite-medvision/samples.html) | Dermoscopy and chest X-ray cases analysed live: preprocessing, probability, occlusion explanation, and the Python reference value for each file |
| [Analyse an image](https://tahmidashraf.github.io/crosssite-medvision/studio.html) | Upload a JPEG, PNG or uncompressed DICOM; animated probability gauge, explanation map with adjustable opacity, downloadable one-page PDF report (A4) |
| [Validate on your data](https://tahmidashraf.github.io/crosssite-medvision/validate.html) | External validation for another site: load a labelled folder (one sub-folder per class) or images plus a CSV, and get AUROC with a bootstrap interval, sensitivity and specificity at an adjustable threshold, ROC curve, confusion matrix, score distributions and a CSV of predictions. A demo set of 80 held-out PneumoniaMNIST test images is included |
| [Research](https://tahmidashraf.github.io/crosssite-medvision/research.html) | Methods and interactive charts read from `results/*.json` |

The JavaScript reimplements the preprocessing (Shades-of-Gray, centre crop, area and OpenCV-style bilinear resampling, DICOM windowing). On the 14 sample images its predictions match the Python pipeline to within 1.2 percentage points, and on the 80-image demo set the browser's AUROC (0.940) matches Python's (0.941). **It is research software, not a medical device.**

## Repository layout

```
medcv/preprocess.py     colour constancy, hair removal, CLAHE, resizing, normalisation
medcv/backbone.py       frozen MobileNetV3-Small feature extractor
scripts/01_extract_derm.py   embeddings for every dermoscopy image and preprocessing variant
scripts/02_eval_derm.py      random split, lesion-grouped CV, leave-one-site-out, bootstrap CIs
scripts/03_eval_cxr.py       chest X-ray track (raw vs CLAHE)
scripts/04_export_onnx.py    final model -> docs/model/derm_malignancy.onnx
scripts/05_figures.py        figures from results/*.json
scripts/06_samples.py        dermoscopy sample images with Python reference predictions
scripts/07_export_cxr_onnx.py   chest X-ray model -> docs/model/cxr_pneumonia.onnx, X-ray samples
scripts/08_demo_set.py       80 held-out PneumoniaMNIST test images for the validation demo
scripts/09_anim_assets.py    thumbnails and occlusion maps for the overview animation
results/                     derm_results.json, cxr_results.json
docs/                        five-page website (css/, js/), ONNX models, samples, figures
```

## Reproducing

```bash
pip install -r requirements.txt
# download HAM10000_images_part_1.zip, _part_2.zip and HAM10000_metadata.tab from the Dataverse record
# into one folder (e.g. data/) and unzip the images there
python scripts/01_extract_derm.py data          # about 12 minutes on a laptop CPU
python scripts/02_eval_derm.py data
python scripts/03_eval_cxr.py data              # downloads PneumoniaMNIST
python scripts/04_export_onnx.py data colour_constancy
python scripts/06_samples.py data
python scripts/07_export_cxr_onnx.py data
python scripts/08_demo_set.py data
python scripts/05_figures.py
python -m http.server --directory docs          # open http://localhost:8000
```

## Limitations

- Three of the four sites belong to one institution in Vienna, so most of the site shift here is a change of dermatoscope or clinic workflow rather than of country or population.
- MoleMax and DIAS have few malignant cases (26 and 72), so their intervals are wide.
- The backbone is frozen. Fine-tuning would raise the scores but would not by itself remove the site effect.
- PneumoniaMNIST comes from a single hospital, so the X-ray track tests preprocessing only.
- HAM10000 contains mostly lighter skin types; nothing here says how the model behaves on darker skin.

## Licence and citation

Code: MIT License. HAM10000 images (including the six samples in `docs/samples`) are CC BY-NC 4.0: P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data* 5, 180161 (2018). PneumoniaMNIST: J. Yang *et al.*, "MedMNIST v2," *Scientific Data* 10, 41 (2023).

## Contact

Md. Tahmid Ashraf Chowdhury, Department of Computing, Universiti Teknologi PETRONAS, Malaysia.
