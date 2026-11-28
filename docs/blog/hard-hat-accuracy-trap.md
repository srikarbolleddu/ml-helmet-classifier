---
slug: hard-hat-accuracy-trap
title: My hard-hat detector was "93% accurate". Here's the number that actually mattered
excerpt: Rebuilding a computer-vision notebook as a live service showed me how weighted metrics hide the cases you care about, how far a small CNN gets with enough data, and how to show where a model looked without any gradients.
tags: Machine Learning, Computer Vision, Transfer Learning, ONNX, MLOps
readTimeMinutes: 7
indexForRag: true
---

The course version of this project (HelmNet, in the UT Austin Post-Graduate Program in AI & Machine
Learning) trained VGG16 to tell whether a worker wears a hard hat, on 631 images. Its best models
scored a perfect 1.0 on validation. Rebuilding it as a public service on 5,000 real
construction-site photos gave me numbers far less flattering, and far more useful.
[Try the demo](https://srikarbolleddu.com/projects/image-classification#demo) or
[read the code](https://github.com/srikarbolleddu/ml-helmet-classifier).

## The data: heads, not photos

The [Hard Hat Workers](https://huggingface.co/datasets/Voxel51/hard-hat-detection) dataset (CC0)
labels every head in 5,000 site photos as `helmet` or `head` (no helmet). I cropped each labelled
head as a square with some margin and resized it to 112x112: **24,494 crops, 23% without a hard
hat**.

One rule mattered more than any model choice: **split by photo, not by crop.** Crops from one scene
share lighting, background and often the same people. Put some in training and some in testing and
the model is graded partly on scenes it has already seen.

## The accuracy trap

With 23% positives, a "model" that always answers "hard hat" is **78% accurate** and catches no one
at risk.

The notebook reported recall like this:

```python
recall = recall_score(target, pred, average="weighted")
```

`average="weighted"` averages each class's recall, weighted by how common the class is. Work through
the algebra and it is **exactly accuracy**. My model's "weighted recall" was 92.8%, and so was its
accuracy. Neither says how many workers without a hard hat it misses.

The honest number is recall on the minority class: of the workers with no hard hat, how many does
the model flag? Mine flags **90.5%**, with **79%** of its alerts correct.

## The threshold is a safety decision

At the default 0.5 threshold the model flags 82% of bare heads with 88% precision. A missed worker
is a safety risk; a false alarm costs a supervisor a glance. So I chose the threshold on validation
photos as the highest one that still catches 90%: **0.31**. On the test photos that gave 90.5%
recall. The demo's Explore panel lets you drag the threshold and watch the confusion matrix move.

## Transfer learning vs a small CNN: closer than I expected

| Model (test photos) | PR-AUC | Recall | Precision |
|---|---|---|---|
| **VGG16 transfer + augmentation** | **0.932** | **90.5%** | **79.3%** |
| VGG16 transfer | 0.930 | 91.0% | 77.9% |
| Small CNN from scratch | 0.927 | 86.9% | 81.7% |

With 17,000 training crops, a four-layer CNN trained from scratch nearly matches VGG16 pretrained
on ImageNet. On validation it was even slightly ahead. Pretrained features matter most when data
is scarce, like the course's 631 images. With enough data the gap shrinks to almost nothing.

I still shipped VGG16, as I'd planned before training, for a reason the table doesn't show.

## A heatmap with no gradients

The VGG16 model is deliberately simple at the top: average the 7x7 grid of final features, then one
linear layer. Because averaging and a linear layer commute, applying the layer to **each grid
cell** gives a 7x7 map whose average *is* the model's score (plus a bias):

```python
cam = torch.einsum("nkhw,k->nhw", feature_maps, weights)
logit = cam.mean(dim=(1, 2)) + bias
```

That's a class activation map, and here it's exact rather than an approximation. The exported ONNX
model returns both outputs in one forward pass, so the live API shows where the evidence came from
without gradients or extra compute.

## From notebook to service

- **One preprocessing module** crops, resizes and normalises for training and for uploads.
- **ONNX Runtime instead of PyTorch** at serving time: the Lambda image needs a 59 MB model file
  and onnxruntime, not a 2 GB framework. The training script checks that the export matches PyTorch
  to within 1e-6.
- **Uploads are resized in the browser** to a 112x112 JPEG of about 5 KB, then validated again on
  the server: format, size, and image dimensions read from the header before decoding.
- **The model file is checksum-verified** against its manifest before it's loaded.

## Takeaways

1. **Never report weighted recall on imbalanced data.** It's accuracy in disguise.
2. **Report recall on the class you care about,** and pick the threshold as a deliberate trade-off.
3. **Split by photo** (or patient, or customer): whatever unit leaks information.
4. **Test whether transfer learning is earning its keep.** With enough data, a small model may match it.

[Try the demo](https://srikarbolleddu.com/projects/image-classification#demo) ·
[Read the code](https://github.com/srikarbolleddu/ml-helmet-classifier)

*Project from the UT Austin Post-Graduate Program in AI & Machine Learning (HelmNet), rebuilt on the
Hard Hat Workers dataset (CC0).*
