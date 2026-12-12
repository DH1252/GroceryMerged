# GroceryMerged

Image classification dataset with 104 grocery classes, built from two public datasets.

## Sources
- Grocery Store Dataset (Klasson et al., WACV 2019): 81 fine-grained fruit, vegetable and packaged-item classes, 5,421 images.
- Freiburg Groceries Dataset (Jund et al., 2016): 23 of its 25 classes, 4,469 images after cleaning.

## What was done
1. Removed 14 exact duplicate images (all from Freiburg).
2. Removed Freiburg `juice` and `milk`, which overlap with the brand-level juice and milk classes of the Grocery Store Dataset.
3. Pooled all remaining images and split them 70/20/10 per class (stratified, seed 42): train 6,923, val 1,978, test 989.
4. Augmented the train split only, up to at least 150 images per class (9,052 augmented images, marked is_aug = 1). Val and test contain original images only.

Augmentation: random resized crop (scale 0.7-1.0), horizontal flip, rotation up to 20 degrees, brightness/contrast/saturation jitter of 0.3, no hue change.

## Structure
    train/<class>/*.jpg
    val/<class>/*.jpg
    test/<class>/*.jpg
    train.csv, val.csv, test.csv, classes.csv

CSV columns: rel_path, label, label_id, source, coarse, orig_split, orig_file.
train.csv also has is_aug and aug_of (the original image an augmented copy was made from).
orig_split is the split in the original Grocery Store Dataset (train, val or test), or none for Freiburg images.

## Usage notes
- Loading train/ with ImageFolder includes the augmented images. For originals only, filter train.csv on is_aug == 0.
- The split is random. Photos from the same shop and session can appear in both train and test, so test accuracy is likely higher than on a store-disjoint split. Use orig_split to rebuild the official Grocery Store split.
- Grocery Store classes have only about 4-7 test images each, so per-class test results are noisy. Report macro averages.

## Tuning image framing and resolution

From this folder, run `python -m src.clean_dataset` once after restoring the image directories, or use the team's existing `data_clean/`. The `fit` mode resizes each image proportionally and extends its edges to fill a square. It keeps the full frame during resizing and uses the existing training augmentations. The trainer also uses `fit` for validation, testing, and inference with the saved checkpoint unless you explicitly set `--eval-crop-mode`.

Start with the same model and split for each run. These examples use the default SE-ResNeXt50 and the merged split with the Klasson test holdout.

```sh
python -m src.train --split-prefix splits_store_disjoint/merged_ --img-size 256 --eval-img-size 288 --output-dir outputs/tuning/baseline
python -m src.train --split-prefix splits_store_disjoint/merged_ --img-size 256 --eval-img-size 288 --train-crop-mode fit --output-dir outputs/tuning/fit
python -m src.train --split-prefix splits_store_disjoint/merged_ --img-size 320 --eval-img-size 320 --train-crop-mode fit --output-dir outputs/tuning/fit_320
```

Use validation macro-F1 to choose a run and check per-class recall in `val_best_per_class.csv`. If 320 runs out of GPU memory, add `--batch-size 16 --grad-accum 4` to all three commands to keep the batch settings comparable. Raising the input size can preserve detail in images with a higher native resolution.

## Citation
- M. Klasson, C. Zhang, H. Kjellstrom. A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels. WACV 2019.
- P. Jund, N. Abdo, A. Eitel, W. Burgard. The Freiburg Groceries Dataset. arXiv:1611.05799, 2016.

## License
TODO: check the licenses of both source datasets and state the terms here before sharing.
