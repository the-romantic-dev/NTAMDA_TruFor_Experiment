# TruFor on AIIJC 2026 / Open Images

The selection contains 1899 modified images from distinct Open Images sources.
Selection exclusions: nonbinary_mask = 961, size_mismatch = 93, unverified_source_id = 1. Verified binary masks were evaluated at native resolution.

| Dataset or edit method | Images | F1 best (n) | F1 @ 0.5 (n) | Δ best | Δ @ 0.5 |
|---|---:|---:|---:|---:|---:|
| CocoGlide | 512 | 0.719951 (512) | 0.522640 (511) | +0.000000 | +0.000000 |
| AIIJC 2026 / Open Images | 1899 | 0.582394 (1899) | 0.491666 (1899) | -0.137557 | -0.030975 |
| brushnet | 105 | 0.757611 (105) | 0.633374 (105) | +0.037659 | +0.110734 |
| inpaintanything | 788 | 0.645606 (788) | 0.553983 (788) | -0.074345 | +0.031342 |
| powerpaint | 102 | 0.818144 (102) | 0.667743 (102) | +0.098193 | +0.145103 |
| removeanything | 904 | 0.480341 (904) | 0.401019 (904) | -0.239610 | -0.121622 |

Δ is the score minus the locally reproduced CocoGlide score. Each metric averages its
finite per-image values. The author evaluator excludes the mask boundary, chooses the
better orientation using ground truth, and selects the best threshold per image for F1 best.
After boundary filtering, 11 masks had no retained forged pixels and
0 had no retained pristine pixels. Finite author scores are kept for these masks.

Edit methods, input sizes, image encoding and mask distributions differ across datasets.
Method rows describe the selected subset and do not isolate the causal effect of the editing method.
Only aligned binary masks are included. The selection can therefore favor particular edit settings.

Inference environment: NVIDIA GeForce RTX 3070, PyTorch 2.5.1+cu121, seed 42.
Checkpoint SHA-256: `ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844`.
AIIJC source CSV SHA-256: `ade980a25286c833aae6c36f4e0f2e8a1b0bd949041b374f2778081be1f8d445`.
AIIJC run manifest SHA-256: `8b6783bbff091403f306b28883cb5e5e5053e84b69f6f81118bbbe9669a06aa0`.
CocoGlide per-image metrics SHA-256: `91a676a87e81646a522e0860110ecbea38f5bb3af7cc10898080f88130374aa4`.
