# Journey: re-implementing X2CT-GAN

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Paper study | How does a 2D-to-3D generator keep spatial meaning? | Connection A, B and C, and why the lateral view must be permuted | Build each block separately before the whole model |
| 2. Data | Can LIDC-IDRI be turned into training pairs? | DICOM CT resampled to 1 mm, cropped to 256, saved with two X-rays in HDF5 | Reuse the official module names for the first model |
| 3. First model and losses | Do generator, discriminator and losses train together? | UNet-like multi-view generator, 3D PatchGAN, GAN, WGAN-GP and L1 losses; loss weights tuned by hand | Consolidate into one clean pipeline |
| 4. Consolidated pipeline | Can one notebook go from DICOM to a rendered volume? | Encoders, Connection B and C, 3D decoder, projection loss, trainer, tester | Present in the lab |
| 5. Write-up (2026) | What does the run actually show? | Train, validation and test are one patient; X-rays are not DRRs; the window hides the lungs | Patient-level protocol and a mean baseline in `eval/` |

## 1. Paper study

The question that made the paper worth re-implementing is how a network adds a dimension.
X2CT-GAN answers it with three connections:
1. A fully connected bridge carries global context.
2. Connection B copies each 2D feature map along the missing axis and refines it with 3D convolutions.
3. Connection C fuses the frontal and lateral blocks after permuting the lateral one, so that both share the same axes.

I worked through the axis bookkeeping on paper before writing code.
It is the part that silently breaks if it is wrong, because the shapes still match.

## 2. Data

LIDC-IDRI provides chest CT as DICOM series.
The preprocessing reads the slices, resamples them to 1 mm voxels, crops or pads to 256 cubed and applies an intensity window.
The two X-rays go through the same normalisation at 256 x 256.
Everything for one patient is saved in one HDF5 file, so slow DICOM work runs once.
For the X-rays I used the patient's own radiographs from a separate DICOM series, which was the quickest path to a pair.
Section 5 explains why that choice needs revisiting.

## 3. First model and losses

The first model followed the module names of the authors' code: a multi-view UNet-like dense generator, a transpose-and-add fusion and an N-layer 3D discriminator.
I also wrote a WGAN-GP loss as an alternative to LSGAN and tried shifting the weights.
In one run the GAN loss weight fell to 0.5 and the reconstruction weight rose to 50, with a step decay at epoch 60 of 80.
Heavier reconstruction weight kept the volume from drifting early on, which matched the paper's choice of a large L1 weight.

## 4. Consolidated pipeline

The final notebook rebuilds everything in one place:
- CT and X-ray preprocessors and the HDF5 writer.
- 2D encoders, Connection B and C, a 3D decoder and a 3D PatchGAN.
- LSGAN, L1 (weight 100) and a mean-projection loss (weight 10).
- A trainer with checkpoints and loss plots.
- A tester that reports PSNR, MAE and SSIM and renders slices and a 3D view.

A random-tensor mode trains on noise purely to check that shapes and gradients flow.

## 5. Write-up

Reading the notebook again for this repository, I found three things.

First, the train, validation and test datasets are all built from the same volume.
That is fine for a wiring test but means no score from the run says anything about new patients.

Second, the X-rays are real radiographs, not projections of the CT.
The paper renders DRRs from each CT so that input and target share one geometry.
My pairs come from different acquisitions and poses, so the projection loss compares images that do not line up.

Third, the soft-tissue window (-160 to 240 HU) clips all lung tissue to one value.
The generator is never asked to reconstruct what a chest X-ray mostly shows.

None of this changes the value of the exercise, which was understanding the architecture.
It does change what the repository should claim.
The README now states that no held-out evaluation exists.
`eval/volume_metrics.py` provides the patient-level split, local 3D SSIM and a mean-of-training baseline that a real evaluation needs.
