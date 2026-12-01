# Dataset Notes – Version 2

Date: 2026-02-24  

## Issue Identified

During evaluation of prediction outputs, it was observed that a subset of images 
(Z__1755__CC to Z__1927__CC and corresponding NC variants) did not have 
corresponding label files.

These images were present in the dataset but lacked ground-truth annotations.
As a result, the model predictions on these images were evaluated against
empty ground truth, potentially affecting validation metrics (false positives).

## Correction Applied

The affected images (CC and NC variants) were removed from the dataset.

Specifically removed:
- Z__1755__CC to Z__1927__CC
- Z__1755__NC to Z__1927__NC

Total removed images: 346

After removal, the dataset was rebuilt using:

prepare_dataset_grouped_split.py

The same split logic and random seed (seed=42) were used to ensure 
deterministic dataset generation.

## Impact on Dataset

- No label content was modified.
- No new images were added.
- No bounding boxes were changed.
- Only images without corresponding label files were removed.

The dataset structure and class definitions remain unchanged.

This corrected dataset is referred to as Dataset Version 2 (v2).