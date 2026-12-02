TODO plan

## 1. Add docstrings

- [x] module-level docstring
- [x] functions: mask2image, hex_to_rgb, add_noise, image_rgb2lab, build_bpt_from_image, plot_owen_values
- [x] classes: BaseSegment, AxisAlignedSegment, BPT, BPT_Segment, Coalition, Explainer

## 2. Fix deprecated NumPy

- [x] replace np.bool with bool or np.bool\_ in Explainer.**init** and empty_mask.

## 3. Improve exceptions

- [ ] replace generic Exception() with NotImplementedError
- [ ] replace input errors with ValueError / TypeError

## 4. Add type hints

- [ ] especially for image arrays, masks, model function, and return values

## 5. Separate files

- [ ] Make Seperate files
  - [ ] segments.py
  - [ ] tree.py
  - [ ] explainer.py
  - [ ] visualization.py
  - [ ] utils.py

## 6. Add tests

- [ ] Add unit tests
  - [ ] test RGB/grayscale BPT creation
  - [ ] test invalid image dtype
  - [ ] test output shape of explain_instance
  - [ ] test AA vs BPT mode

## 7. Add examples

- simple PyTorch image classifier example
- ShapBPT vs axis-aligned baseline
- visualization notebook

## Improve:

1. [ ] Handles complex large images:
   - [ ] Inlcude `dont always use  individual pixels, but small rectangles if the image is excessively large` to deal with `ShapBPT exceeds the available memory, with a projected requirement of 1.8 TB` highlighted from [`A Search Worth a Billion Pixels: Explaining Gigapixel Classifiers`](https://www.semanticscholar.org/reader/4eca9cf7c942a83b3b0012a8f3e1996cb7723123)
