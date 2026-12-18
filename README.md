<div align="center">

# 🫁 X2CT-GAN Re-implementation

### Two flat X-rays in, a 3D CT volume out: rebuilding a dimension-raising GAN from the paper

<img src="https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch from scratch"> <img src="https://img.shields.io/badge/GAN-3D-7C3AED?style=for-the-badge" alt="GAN 3D"> <img src="https://img.shields.io/badge/Paper-CVPR%202019-1D4ED8?style=for-the-badge" alt="Paper CVPR 2019"> <img src="https://img.shields.io/badge/Hongik-AIA%20Lab-0369A1?style=for-the-badge" alt="Hongik AIA Lab">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| CT gives 3D but costs dose and money; an X-ray is cheap but flattens everything onto one plane | A full re-implementation: DICOM to HDF5, two 2D encoders lifted into 3D, view fusion, 3D decoder, PatchGAN and projection losses | Runs end to end on one LIDC-IDRI patient<br>No held-out evaluation yet, so **no accuracy claim**<br>Found that the inputs are real radiographs, not projections of the CT as in the paper |

| | |
|---|---|
| Where | Artificial Intelligence Application (AIA) Lab, Hongik University, research intern |
| When | 2024 (uploaded in July 2025) |
| My role | Paper study and full re-implementation: preprocessing, generator, discriminator, losses, training and test loops |
| Data | LIDC-IDRI (public chest CT collection, The Cancer Imaging Archive), not redistributed here |

## 📌 Overview

A PyTorch re-implementation of X2CT-GAN (Ying et al., CVPR 2019).
It reconstructs a 3D chest CT volume from just two orthogonal X-rays, one frontal and one lateral.
I wrote every part of the pipeline from the paper:
- DICOM-to-HDF5 preprocessing.
- Two 2D encoders that lift their features into 3D.
- A fusion block that aligns the two views, and a 3D decoder.
- A 3D PatchGAN discriminator.
- An LSGAN, L1 and projection loss.
- PSNR, MAE and SSIM metrics.

The pipeline runs end to end on one LIDC-IDRI patient.
It has **not yet been evaluated on held-out patients**, so this repository makes no accuracy claim.
The Evaluation section says why and lays out the protocol to get one.

## 💡 Why this exists

> 📸 *Two photos of a closed box, one from the front and one from the side. How much of what is inside can you guess?*

A CT scan gives a full 3D view but is built from hundreds of projections, with the dose and cost that implies. A chest X-ray is cheap and low-dose, but flat. X2CT-GAN asks whether two X-rays at right angles carry enough information for a network to infer the missing depth. If they do, a rough 3D view becomes available where only radiography is possible.

I took it on for a second reason: it is the hardest kind of generative problem, **going up a dimension**. Re-implementing it forces you to understand how 2D features become a volume, how two views are aligned in 3D, and how a projection loss ties the output back to the input.

**The question:** can I rebuild it from the paper alone, and what does it really learn?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    F(["🩻 Frontal X-ray"]):::input --> E1["🧱 2D encoder A"]:::ai
    L(["🩻 Lateral X-ray"]):::input --> E2["🧱 2D encoder B"]:::ai
    E1 --> C1["⬆️ Lift 2D to 3D"]:::ai
    E2 --> C2["⬆️ Lift 2D to 3D"]:::ai
    C2 --> PR["🔄 Rotate to align views"]:::rule
    C1 & PR --> FU["🔗 3D fusion"]:::ai
    FU --> DEC["🧊 3D decoder"]:::ai
    DEC --> CT["🫁 CT volume 256 cubed"]:::out
    CT --> D["⚔️ 3D PatchGAN critic"]:::warn
    CT --> PJ["📽️ Projection loss<br/>back to the X-rays"]:::rule
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Two separate 2D encoders, one per view | One encoder over both images stacked as channels | The views see the body along different axes. Stacking them as channels would mix pixels that do not correspond to the same anatomy |
| Connection B: expand each 2D feature map into a pseudo-3D block, then refine with 3D convolutions | A fully connected reshape alone | It keeps spatial structure along the two axes the view does see. The network only has to infer the missing axis |
| Connection C: permute the lateral block so that its axes match the frontal one, then fuse with 3D convolutions | Plain averaging of the two blocks | Without the permutation, "depth" in one view would be added to "width" in the other |
| LSGAN + L1 (weight 100) + projection loss (weight 10) | Adversarial loss alone | L1 anchors the voxel values and the GAN term sharpens texture. The projection term checks that the volume, projected back, looks like the input X-rays |
| 3D PatchGAN discriminator (3 layers) | A global discriminator | It judges local realism of patches, which suits volumes that are far larger than one decision can cover |
| HDF5 per patient: CT volume plus both X-rays | Loading DICOM on the fly | DICOM decoding and resampling to 1 mm spacing are slow, so they should run once |
| Adam 2e-4, betas (0.5, 0.999), batch 1 | The PyTorch defaults | The paper's learning rate and beta1, kept so that results could be compared. The paper's linear decay is configured (`n_epochs_decay`) but not yet attached to a scheduler |

## 🚀 Quick start

```bash
pip install torch numpy h5py pydicom SimpleITK scipy matplotlib tqdm
```

1. Download LIDC-IDRI from The Cancer Imaging Archive.
2. Set the CT series and X-ray paths in `notebooks/06_full_pipeline.ipynb` (step 1). It resamples to 1 mm, crops or pads to 256 and writes one HDF5 file per patient.
3. Run the remaining steps of the same notebook: networks, training, test and visualisation.
4. Use `eval/volume_metrics.py` for a patient-level split, 3D SSIM and the mean-volume baseline (self-check: `python eval/volume_metrics.py`).

Notebooks 01 to 05 are the earlier step-by-step versions of each component.
They are kept to show how the design evolved.

## 📊 Evaluation

### What exists today

The notebooks were run on Colab, and no outputs were saved with them.
More importantly, every dataset in the final pipeline is built from the same patient:

```python
train_dataset = SimpleX2CTDataset(ct_volume, xray_front, xray_side)
val_dataset   = SimpleX2CTDataset(ct_volume, xray_front, xray_side)
test_dataset  = SimpleX2CTDataset(ct_volume, xray_front, xray_side)
```

Any PSNR or SSIM this run prints is training fit on LIDC-IDRI-0001, not reconstruction quality.
A model that memorizes the one volume scores PSNR = infinity and SSIM = 1.
What such a run is good for is checking that the components fit together.
It checks that two 256 x 256 images become a 256-cubed volume, that the three losses back-propagate and that checkpoints save and load.
The notebook also contains a version that trains on random tensors for exactly this purpose.

### Three design issues found while writing this up

1. **The X-rays are not projections of the CT.** The two inputs are the patient's own radiographs from a separate DICOM series. The paper instead computes DRRs from each CT, so input and target share one geometry, and uses CycleGAN to bridge the style gap to real X-rays. With real radiographs taken standing and a CT taken lying down, the projection loss compares images that do not line up.
2. **The intensity window hides the lungs.** The CT is clipped to a soft-tissue window (level 40, width 400, so -160 to 240 HU). Lung tissue, most of what a chest X-ray shows, lies far below -160 HU and becomes one flat value. The generator is never asked to reconstruct it.
3. **The projection is a mean, not a ray-cast.** Averaging voxels along one axis is a reasonable stand-in for a parallel-beam DRR. It should be named as such when comparing with the paper.

### The protocol that would produce a real number

`eval/volume_metrics.py` implements it:
1. Split by patient into train, validation and test sets, never by slice.
2. Report MAE, PSNR and local 3D SSIM on the test patients.
3. Always report the **mean-of-training volume** next to the model.

The baseline matters.
On synthetic phantoms in the self-check, the plain average of the training volumes scores better MAE and SSIM (0.0115 and 0.928) than a sharp reconstruction with slight noise (0.0155 and 0.534).
Without that baseline in the table, a blurry model can look good.

## 🔭 What came next

The re-implementation taught me the 2D-to-3D machinery and, more lastingly, how easy it is to evaluate a generative model on the data it was fitted to.
Both lessons carried into my later work.
The DGIST projects ([Needle-insertion-force-prediction](https://github.com/chaechae618/Needle-insertion-force-prediction), [Medical-Robotic-Arm-Segmentation](https://github.com/chaechae618/Medical-Robotic-Arm-Segmentation)) are about medical signals and images.
Each of their write-ups starts from "which samples were held out?".

Roadmap:
1. Generate DRRs from each CT (frontal and lateral, parallel or cone beam) so that inputs and targets align.
2. Normalise HU over a wide range that keeps the lungs, for example -1000 to 1000.
3. Train on at least several hundred LIDC-IDRI patients with a patient-level split, and report the protocol above with the mean baseline.
4. Add an ablation with a single view against two views, to reproduce the paper's main claim on my own pipeline.

## 🗂️ Repository layout

```
notebooks/01_data_preprocessing.ipynb     DICOM CT and X-ray loading, resampling, cropping
notebooks/02_image_pool_and_metrics.ipynb image pool for the discriminator, MSE, PSNR, cosine similarity
notebooks/03_losses.ipynb                 GAN, WGAN-GP and reconstruction losses
notebooks/04_model_definition.ipynb       first generator and discriminator, after the official module names
notebooks/05_training.ipynb               early training loop and loss-weight experiments
notebooks/06_full_pipeline.ipynb          consolidated pipeline: preprocessing to visualisation
eval/volume_metrics.py                    patient split, MAE, PSNR, 3D SSIM, mean baseline
docs/JOURNEY.md                           how the implementation evolved
```

## 🧠 What I learned

Implementing a paper and reproducing it are different milestones.
I reached the first: every block works and the shapes are right.
Reaching the second needs aligned data, the right intensity window and a test set of patients the model has never seen.
