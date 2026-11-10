# Zero-shot / pretrained metric monocular depth foundation models for per-object distance on KITTI (state as of Nov 2026)

Note: all facts come from WebFetch/WebSearch calls on 2026-11-10. Items not confirmed are marked "unverified". Fetch tool summaries were produced by a small model, so exact numbers should be re-checked against the papers before going into the thesis.

## 1. Venue and peer-review status

### Takeaway
Peer-reviewed: Metric3D v2 (TPAMI 2024), UniDepth (CVPR 2024 highlight), Depth Pro (ICLR 2025), MoGe v1 (CVPR 2025 oral), UniDepthV2 (probably TPAMI 2025, DOI-based only), DistFormer (CVIU). arXiv-only: MoGe-2, Depth Anything 3, MoGe-3, ZoeDepth.

### Cited Findings
- Metric3D accepted to ICCV 2023; Metric3Dv2 accepted to TPAMI (Aug 2024) — [Metric3D README](https://github.com/YvanYin/Metric3D)
- UniDepth (V1) CVPR 2024 highlight; UniDepthV2 listed "under submission" on README, arXiv 2502.20110, released 28.02.2025 — [UniDepth README](https://github.com/lpiccinelli-eth/UniDepth)
- UniDepthV2 arXiv page has a related DOI 10.1109/TPAMI.2025.3628473 (suggests TPAMI, page itself does not confirm); v2 revised 18 Dec 2025 — [arXiv 2502.20110](https://arxiv.org/abs/2502.20110)
- Depth Pro: ICLR 2025, arXiv 2410.02073 — [ml-depth-pro README](https://github.com/apple/ml-depth-pro)
- MoGe (v1) CVPR 2025 Oral; MoGe-2 arXiv-only (2507.02546, no venue listed) — [MoGe README](https://github.com/microsoft/MoGe), [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- Depth Anything 3: arXiv 2511.10647 (Nov 2025), no venue stated — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- MoGe-3: arXiv 2607.17967 (20 Jul 2026), no venue, no code link found, no training data/KITTI info — [arXiv](https://arxiv.org/abs/2607.17967)
- ZoeDepth: arXiv 2302.12288, repo archived/unmaintained by Intel — [ZoeDepth repo](https://github.com/isl-org/ZoeDepth)
- DistFormer published in Computer Vision and Image Understanding (journal) — [WebSearch result / arXiv 2401.03191](https://arxiv.org/html/2401.03191v2)
- No source found for UniDepthV3 or Metric3D v3 — [search](https://www.google.com/search?q=UniDepthV3) (negative result; one search only)

### Inferences
- For a peer-reviewed table, Metric3D v2, UniDepth (V1 or V2) and Depth Pro are safest to cite.

### Gaps
- UniDepthV2 TPAMI acceptance not confirmed by an official page (only DOI hint).

## 2. Code, license, checkpoints, sizes

### Takeaway
Permissive: Metric3D (BSD-2), MoGe (MIT), DA3 small/base/metric/mono (Apache-2.0), Depth Pro (Apple custom, see below). Non-commercial: UniDepth (CC BY-NC 4.0), DA3 large/giant (CC BY-NC). Thesis use is likely fine under all of them, but verify.

### Cited Findings
- Metric3D: BSD-2-Clause code; ckpts v1-T/L (ConvNeXt), v2-S (ViT-S), v2-L (ViT-L), v2-g (ViT-giant2); ONNX on HF; commercial inquiries contact listed — [README](https://github.com/YvanYin/Metric3D)
- Metric3D v2 params: Depth Pro paper cites 1.378G params for Metric3D v2 (the giant variant presumably) — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- UniDepth: CC BY-NC 4.0; HF `lpiccinelli`: V1 ConvNeXt-L / ViT-L; V2 ViT-S, ViT-B, ViT-L (`unidepth-v2-vits14/vitb14/vitl14`); README gives no param counts — [README](https://github.com/lpiccinelli-eth/UniDepth)
- Depth Pro: 504M params; code license is a custom Apple license (permits use/modify/redistribute, no commercial restriction in the text read); HF weights tagged `apple-amlr` (terms not read); checkpoint via `get_pretrained_models.sh`; README says it is a re-trained reference implementation, close to but not exactly the paper's numbers — [LICENSE](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE), [HF card](https://huggingface.co/apple/DepthPro), [README](https://github.com/apple/ml-depth-pro), [paper Table 5](https://arxiv.org/html/2410.02073)
- Depth Anything V2 Metric: Small 24.8M, Base 97.5M, Large 335.3M; indoor (Hypersim) and outdoor (Virtual KITTI 2) checkpoints; max_depth 80 outdoor; the metric_depth page states no license — [DAv2 metric_depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth). (DAv2 Small is Apache-2.0, Base/Large/Giant CC-BY-NC in my memory; unverified here.)
- MoGe: code MIT (DINOv2 part Apache-2.0). MoGe-1 `moge-vitl` 314M no metric; MoGe-2 `moge-2-vitl` 326M, `-vitl-normal` 331M, `-vitb-normal` 104M, `-vits-normal` 35M, all metric — [MoGe README](https://github.com/microsoft/MoGe)
- Depth Anything 3: repo Apache-2.0; DA3METRIC-LARGE 0.35B Apache-2.0; DA3MONO-LARGE 0.35B Apache-2.0; DA3-BASE 0.12B and SMALL 0.08B Apache-2.0; DA3-LARGE-1.1 0.35B, DA3-GIANT-1.1 1.15B, DA3NESTED-GIANT-LARGE-1.1 1.40B are CC BY-NC 4.0; the `-1.1` versions fix a training bug, better on street scenes — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- ZoeDepth: MIT; ZoeD_N, ZoeD_K, ZoeD_NK; archived — [repo](https://github.com/isl-org/ZoeDepth)

### Inferences
- Because licenses differ per checkpoint (DA3, DAv2), record the exact HF checkpoint name and license in the thesis table.

### Gaps
- PatchFusion: not researched (tool budget); it is a ZoeDepth/Boost-style tiled refiner, likely slow and not a strong KITTI candidate (unverified).
- Depth Pro apple-amlr terms not read; Metric3D HF weights license not checked.

## 3. Does training data include KITTI? (leak risk across the day split)

### Takeaway
No candidate's main zero-shot weights list real KITTI in training. Metric3D v2 has a separate KITTI-fine-tuned variant (avoid for a clean test). Virtual KITTI (synthetic) appears in Metric3D v2, Depth Pro and DAv2-metric-outdoor, which gives a synthetic KITTI-like domain prior, not a real-image leak. Note DAv2 outdoor, Depth Pro and Metric3D v2 saw VKITTI2; DA3-metric and UniDepth did not (per lists below).

### Cited Findings
- UniDepth training ensemble: Argoverse2, Waymo, DrivingStereo, Cityscapes, BDD100K, Mapillary-PSD, A2D2, ScanNet, Taskonomy (~3M images); KITTI not in it; KITTI (Eigen split) evaluated zero-shot (caption says baselines are KITTI-trained, UniDepth zero-shot) — [UniDepth paper](https://arxiv.org/html/2403.18913)
- UniDepthV2: training dataset list not visible on abstract page or scripts README; states zero-shot on ten datasets — [arXiv 2502.20110](https://arxiv.org/abs/2502.20110), [scripts README](https://github.com/lpiccinelli-eth/UniDepth/blob/main/scripts/README.md). UniDepthV2 training list = unverified (read the PDF appendix).
- Metric3D v2 training (Table V): DDAD, Lyft, Driving Stereo, DIML, Argoverse2, Cityscapes, DSEC, Mapillary PSD, Pandaset, UASOL, Virtual KITTI, Waymo, Matterport3D, Taskonomy, Replica, ScanNet, HM3D, Hypersim (16M+ images); KITTI only in test list for the zero-shot model; a separate fine-tune on KITTI and NYU is reported — [Metric3D v2 paper](https://arxiv.org/html/2404.15506)
- Depth Pro (Table 15): KITTI only in Testing; training includes VirtualKITTI2, Synscapes, UrbanSyn, TartanAir, Hypersim, etc. (all listed in source) — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- MoGe-2: 24 training datasets (Table A.1), including A2D2, Argoverse2, Waymo, ApolloSynthetic, no KITTI — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- DA3 metric model: 14 datasets (13 named): Taskonomy, DIML Outdoor, DDAD, Argoverse, Lyft, PandaSet, Waymo, ScanNet++, ARKitScenes, Map-free, DSEC, Driving Stereo, Cityscapes; no KITTI — [DA3 paper](https://arxiv.org/html/2511.10647)
- DAv2 Metric: fine-tuned on Hypersim (indoor) and Virtual KITTI 2 (outdoor) — [DAv2 metric_depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
- ZoeDepth: `ZoeD_K` is a KITTI-configured model (repo shows `config_version="kitti"`); that it was fine-tuned on KITTI is from the paper and my memory, unverified here — [repo](https://github.com/isl-org/ZoeDepth). Avoid ZoeD_K for the clean test.

### Inferences
- Many of these datasets (Waymo, Argoverse, DDAD, Cityscapes, DrivingStereo) are driving datasets, so a domain gap to KITTI is small but no direct leakage across D1/D2/D3.
- Checkpoint name matters: use zero-shot `metric3d_vit_large/giant2`, not the KITTI-fine-tuned weights.

### Gaps
- UniDepthV2 and MoGe-2 per-dataset license/leak details only partly read.
- Cannot rule out that KITTI-like images appear indirectly in web-scale pretraining (DINOv2 LVD-142M) — unverified.

## 4. Camera intrinsics input

### Takeaway
Metric3D v2 and DA3-Metric need focal length to convert to metric (you know fx, a big plus). UniDepth(V2) accepts a K matrix optionally and MoGe-2 accepts FOV optionally; Depth Pro estimates focal itself and also accepts `f_px`.

### Cited Findings
- Metric3D: canonical focal 1000.0; intrinsics `cam_in` [fx, fy, cx, cy]; paper says focal length is essential for metric recovery, CSTM maps to canonical camera then de-canonicalizes using real intrinsics; without intrinsics the repo tries 9 default focal settings — [README](https://github.com/YvanYin/Metric3D), [paper](https://arxiv.org/html/2404.15506)
- UniDepth: GT 3x3 K can be passed (as Pinhole) via `model.infer(rgb, camera)`; otherwise predicts own camera (self-prompting) — [README](https://github.com/lpiccinelli-eth/UniDepth), [V2 abstract](https://arxiv.org/abs/2502.20110)
- Depth Pro: does not require intrinsics, outputs `focallength_px`; `model.infer` also takes `f_px` — [README](https://github.com/apple/ml-depth-pro), [HF](https://huggingface.co/apple/DepthPro)
- MoGe: optional GT FOV input (`--fov_x`) improves accuracy (README does not say which versions). MoGe-2 KITTI metric depth: 18.1 AbsRel w/o GT intrinsics vs 8.64 with — [MoGe README](https://github.com/microsoft/MoGe), [MoGe-2 Table B.4](https://arxiv.org/html/2507.02546)
- DA3METRIC-LARGE: `metric_depth = focal * net_output / 300`, where focal is in pixels — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DAv2 Metric: no intrinsics used (not described) — [DAv2 metric_depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

### Inferences
- D1 fx 721.54 vs D3 fx 718.34 differ by about 0.4%, so canonical-camera models give no day-shift penalty if you feed the correct fx per image. Also note that the KITTI image is 1242x375 and the principal point matters for cropping.

### Gaps
- Does DA3-nested (giant+large) take intrinsics at inference? Not verified.

## 5. Reported KITTI numbers

### Takeaway
Dense zero-shot KITTI AbsRel: UniDepth ~0.042–0.052, Metric3D v2 ~0.051–0.052, Depth Pro 0.121, DA3-metric 0.086 (0.067 without teacher), MoGe-2 0.0864 with GT K. The only per-object table found is DistFormer's, with DAv2 only.

### Cited Findings
- UniDepth-V Eigen split: δ1 98.6, AbsRel 4.21, RMS 1.75; UniDepth-C: δ1 97.9, AbsRel 4.69 — [UniDepth Table 3](https://arxiv.org/html/2403.18913)
- UniDepth README: δ1 98.6 (V1), 98.9 (V2) on KITTI — [README](https://github.com/lpiccinelli-eth/UniDepth)
- Metric3D v2 zero-shot KITTI: ViT-L δ1 0.974 / AbsRel 0.052 / RMS 2.511; ViT-g δ1 0.977 / 0.051 / 2.403. Fine-tuned (not usable): 0.985/0.044 and 0.989/0.039 — [Metric3D v2 Table I](https://arxiv.org/html/2404.15506)
- Independent comparison on KITTI (DA3 Table 11; δ1/AbsRel): DepthPro 0.843/0.121; Metric3D v2 0.976/0.051; UniDepthV1 0.978/0.051; UniDepthV2 0.968/0.076; DA3-metric 0.953/0.086; DA3-metric w/o teacher 0.965/0.067 — [DA3 paper](https://arxiv.org/html/2511.10647)
- MoGe-2 KITTI (Rel/δ1): metric depth with GT intrinsics 8.64/93.7 (Metric3D V2 5.25/98.0, UniDepth V1 4.43/98.5); without GT intrinsics 18.1/62.9 (UniDepth V2 8.58/95.4) — [MoGe-2 Table B.4](https://arxiv.org/html/2507.02546)
- Depth Pro's own zero-shot evaluation does not include KITTI (Booster, ETH3D, Middlebury, nuScenes, Sintel, Sun-RGBD); it focuses on boundary sharpness and focal estimation — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- Per-object: DistFormer (CVIU) Table 3, KITTI, all classes, GT boxes, split 3,712/3,768, LiDAR distance as the n-th point (n = 0.1 x points in the 3D box): DAv2-B ABS 27.37%, RMSE 6.11, δ1 72.10%; DAv2-L ABS 27.22%, RMSE 5.65, δ1 74.33%; DistFormer+MoM ABS 10.39%, RMSE 2.95, δ1 93.67%. Authors used original pretrained DAv2 metric weights — [DistFormer v2](https://arxiv.org/html/2401.03191v2)
- No paper found reporting Metric3D / UniDepth / Depth Pro per-object distance on KITTI — [search](https://arxiv.org/html/2401.03191v2) (negative; the search surfaced only DistFormer and generic per-object work)

### Inferences
- The user's DAv2-Small AbsRel 0.14–0.16 (per-object median) is much better than DistFormer's DAv2 27% — different protocol (GT is nearest face of the box here, theirs a LiDAR percentile), so the numbers are not comparable.
- Dense-image AbsRel (~0.05) does not transfer directly to per-object: occlusion, median over box pixels including background, and "nearest face" GT bias. Expect per-object errors several times higher. Use a lower-percentile pixel (e.g., 20–30th) or segment masks instead of box median; this is a method suggestion, not sourced.
- Benchmark rankings conflict by source: Depth Pro 0.121 on KITTI in DA3's table, may be unfavorable since it is trained on mostly synthetic data (inference, unverified).

### Gaps
- UniDepthV2 and Metric3D v2 per-object numbers: none exist in sources; must be measured by us.
- DistFormer "2025 table" the requester mentions: found the CVIU version only (arXiv v2); table matches DAv2 only.

## 6. Runtime, VRAM, install problems (RTX 5060 Ti 16 GB, sm_120, torch >= 2.7 / CUDA 12.8)

### Takeaway
All candidates fit in 16 GB at KITTI resolution. Install friction ranking (best to worst): MoGe-2 and Depth Pro (clean) > UniDepth (needs xformers and torch>=2.4, KNN op only for eval) > DA3 (xformers) > Metric3D (pinned torch 2.0.1 / xformers 0.0.21 / numpy 1.23.1 / mmcv, no sm_120 support; must be patched).

### Cited Findings
- Depth Pro: 2.25 MP depth map in ~0.3 s on a standard GPU (authors); Table 5 on V100: 504M params, 341 ms; Metric3D v2 ~1300 ms, 1.378G params. Python 3.9 conda env, `pip install -e .` — [README](https://github.com/apple/ml-depth-pro), [paper](https://arxiv.org/html/2410.02073)
- MoGe-2 (326M) on A100: 29 ms FP16 / 82 ms FP32 at 1200 tokens, 0.96 GB FP16; 108 ms FP16 at 7200 tokens; pyproject pins a CUDA 13.0 torch wheel index (editable); Python >= 3.10 — [MoGe-2 Table B.3](https://arxiv.org/html/2507.02546), [MoGe README](https://github.com/microsoft/MoGe)
- UniDepth: Linux, Python 3.10+, CUDA 11.8+; xformers can raise "device kernel image is invalid" when system CUDA and torch CUDA mismatch; KNN op (`unidepth/ops/knn`, `compile.sh`) needed only for evaluation; requirements: torch>=2.4.0, xformers>=0.0.26, numpy>=2.0.0, triton>=2.4.0 — [README](https://github.com/lpiccinelli-eth/UniDepth), [requirements.txt](https://raw.githubusercontent.com/lpiccinelli-eth/UniDepth/main/requirements.txt)
- Metric3D v2 requirements: torch==2.0.1, torchvision==0.15.2, xformers==0.0.21, numpy==1.23.1, mmcv unpinned — [requirements_v2.txt](https://raw.githubusercontent.com/YvanYin/Metric3D/main/requirements_v2.txt)
- DA3: `pip install xformers torch>=2 torchvision`; no general VRAM figure (only "<12 GB" for DA3-Streaming); Gaussian head needs gsplat compile — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DAv2: ViT-S/B/L, 24.8M/97.5M/335.3M params — [DAv2 metric_depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

### Inferences
- Metric3D with torch 2.0.1 cannot run on sm_120 (Blackwell needs CUDA >= 12.8 build; torch 2.0.1 ships up to CUDA 11.8 — inference from the user's constraint, not verified in a source). Workaround: unpin torch, use torch 2.7+, drop the xformers pin (DINOv2 falls back to PyTorch attention), and check whether `mmcv` is really imported at inference (the HF/torch.hub path in the README reportedly needs only a few imports; unverified). Budget some time or use the ONNX/HF variants.
- UniDepth's torch>=2.4 and xformers>=0.0.26 requirement is compatible with torch 2.7+ if the installed xformers wheel is built for CUDA 12.8; verify at install (unverified).
- At 1242x375 KITTI images, all models would use well under 16 GB; Depth Pro (fixed 1536x1536 input) is the heaviest at ~4.4 TFLOPs but still fast.

### Gaps
- No measured VRAM on RTX 5060 Ti for any model; no issue-tracker search for Blackwell-specific problems was done.
- Exact VRAM numbers for UniDepth, Metric3D and DA3 are not in the README text.

## 7. Recommendation

### Takeaway
Add UniDepth (V2 ViT-L, GT K fed in) and Metric3D v2 (ViT-L zero-shot, fx fed in) as the two strong baselines; they have the best published KITTI zero-shot numbers, take intrinsics, and have no real KITTI training. If install effort for Metric3D is too high, substitute Depth Pro (clean install, no intrinsics) or MoGe-2 / DA3-Metric (Apache-2.0).

### Cited Findings
- UniDepth and Metric3D v2 best on KITTI in an independent table (AbsRel 0.051 for UniDepthV1 and Metric3D v2; 0.076 for UniDepthV2) — [DA3 Table 11](https://arxiv.org/html/2511.10647); DA3 paper says UniDepthv1/v2 are best on NYUv2 and KITTI
- Both accept GT intrinsics — see section 4.
- Licensing: UniDepth CC BY-NC 4.0 (fine for academic reporting, not products) — [README](https://github.com/lpiccinelli-eth/UniDepth); Metric3D BSD-2 — [README](https://github.com/YvanYin/Metric3D)

### Inferences
- Pick order: (1) UniDepth V1 or V2 ViT-L — easiest to run on modern torch, best KITTI numbers (V1 slightly better on KITTI than V2 in two separate tables, but V2 has the newer code/sizes and confidence output; run both, they are cheap). (2) Metric3D v2 ViT-L (or giant2) with fx — strongest peer-reviewed (TPAMI) and uses focal as an explicit input, which fits your known-fx setup; costs an install patch. (3) Optional low-cost third: Depth Pro (ICLR 2025) as the "no-intrinsics" contrast, MoGe-2 ViT-L as the permissive-license one. Skip ZoeDepth (older, KITTI-tuned heads, archived), PatchFusion (unverified), MoGe-3 (no code, arXiv only), DA3 as primary (arXiv only; worse on KITTI).
- Expect these dense-depth models to still lose to or only tie the pinhole height prior (~0.08) for per-object distance, because the height prior is exploiting class-specific scale. They are best used as independent methods and possibly as complementary features for fusion.
- To keep the day split honest, use the zero-shot ckpts only, never the KITTI-fine-tuned Metric3D or `ZoeD_K`.

### Gaps
- No direct per-object KITTI evidence for the recommended models; our own measurement is required.
