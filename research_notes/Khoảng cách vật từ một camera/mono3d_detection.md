# Trainable monocular 3D detectors on KITTI (2019-2026) as retrain candidates for per-object distance

Research date: 2026-11-10. All facts below come from fetched READMEs or search results. Items marked [UNVERIFIED] were not confirmed from a fetched source. Many READMEs do not state epochs, batch size, GPU memory or training time; those are listed as gaps rather than guessed.

## 1. Venue, code URL, license for each candidate

### Takeaway
All main candidates have MIT or Apache-2.0 code. MonoLSS and MonoCLUE show no license on the fetched page. LeAD-M3D has no public code link on its arXiv page.

### Cited Findings
- MonoDLE (CVPR 2021): MIT. Code is at github.com/xinzhuma/monodle. The README lists Python 3.6 / PyTorch 1.1 / CUDA 9.0. — [repo](https://github.com/xinzhuma/monodle)
- GUPNet (ICCV 2021): MIT. The README says Car / Pedestrian / Cyclist, multi-category training by default. — [repo](https://github.com/SuperMHP/GUPNet)
- GUPNet++: MIT, mmdetection3d-based (mmcv-full 1.6.0, mmdet 2.24.0). Cited as TPAMI 2024. The README says checkpoints are "coming soon" and gives no results. — [repo](https://github.com/SuperMHP/GUPNet_Plus)
- MonoFlex (CVPR 2021): MIT. Needs DCNv2 built via make.sh. — [repo](https://github.com/zhangyp15/MonoFlex)
- MonoCD (CVPR 2024): MIT. Built on MonoFlex, needs DCNv2. The README mentions a MonoCD-E in preparation (March 2026 news), described as DETR-compatible. — [repo](https://github.com/dragonfly606/MonoCD)
- MonoDETR (ICCV 2023): MIT. Needs compiled deformable-attention ops. — [repo](https://github.com/ZrrSkywalker/MonoDETR)
- MonoDGP (CVPR 2025): MIT. Built on MonoDETR. The venue is from the task brief; the README fetch did not state it. — [repo](https://github.com/PuFanqi23/MonoDGP)
- MonoCon (AAAI 2022): Apache-2.0. mmdet3d 0.14 era. — [repo](https://github.com/Xianpeng919/MonoCon)
- DEVIANT (ECCV 2022): MIT. — [repo](https://github.com/abhi1kumar/DEVIANT)
- SMOKE (CVPRW 2020): MIT. — [repo](https://github.com/lzccccc/SMOKE)
- MonoLSS (3DV 2024 per my recollection [UNVERIFIED]): no license shown on the page. Based on GUPNet and DID-M3D. — [repo](https://github.com/Traffic-X/MonoLSS)
- MonoUNI (NeurIPS 2023 per my recollection [UNVERIFIED]): the URL I guessed (jiaweihe1996/MonoUNI) returned 404. The correct repo was not located.
- 2025-2026 candidates reported by search:
  - MonoPRIO (May 2026): MIT. Unified Car/Ped/Cyclist model. — [repo](https://github.com/bigggs/MonoPRIO)
  - MonoCLUE (AAAI 2026, arXiv 2511.07862): no license on the page; needs SAM ViT-H to prepare data. — [repo](https://github.com/SungHunYang/MonoCLUE)
  - MonoIA (CVPR 2026): intrinsic-aware, repo github.com/alanzhangcs/MonoIA. Not fetched. — [search summary](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Towards_Intrinsic-Aware_Monocular_3D_Object_Detection_CVPR_2026_paper.pdf)
  - Mono3DV (arXiv 2601.01036, Jan 2026): no code link found. — [arXiv](https://arxiv.org/abs/2601.01036v1)
  - LeAD-M3D (arXiv 2512.05663, ECCV 2026 submission): claims up to 3.6x faster than prior high-accuracy models. The arXiv page links only a project page, no repo. — [arXiv](https://arxiv.org/abs/2512.05663), [project page](https://deepscenario.github.io/LeAD-M3D/)
  - Also seen in results, not examined: a MonoDiff paper (named as a comparison in the LeAD-M3D abstract).

### Inferences
- MonoDETR, MonoDGP, MonoPRIO and MonoCLUE share one codebase lineage with the same train.sh + yaml interface and the same deformable-attention ops. Setting up one of them makes the others cheap to try.
- MonoCLUE's SAM-guided data prep adds a pretrained-SAM dependency. Check this against the "retrain from ImageNet/DLA only" rule before using it.

### Gaps
- MonoUNI correct repo and license.
- MonoLSS and MonoCLUE license (not stated on the page; check the LICENSE file directly).
- Whether MonoCD-E has been released.

## 2. Training recipe, extra data, codebase dependencies, Blackwell (sm_120) build risk

### Takeaway
The README gives very few concrete recipe numbers, so epochs and GPU memory need to be taken from each config file. The old DCNv2 codebases (MonoFlex, MonoCD, probably MonoDLE and GUPNet via DLA34-DCN) are the highest build risk on RTX 5060 Ti. The DETR-style family needs a small compiled op. The 2026 MonoPRIO is the only one fetched that already targets a modern PyTorch.

### Cited Findings
- MonoDLE: tested on Python 3.6, CUDA 9.0, PyTorch 1.1. Launch is `python ../../tools/train_val.py --config kitti_example.yaml`. Epochs, batch size and time are not in the README. — [repo](https://github.com/xinzhuma/monodle)
- GUPNet: tested on Python 3.6, PyTorch 1.1, CUDA 9.0. The example command uses 3 GPUs. The README says ROI-align has no reproducible implementation, so results vary between runs. — [repo](https://github.com/SuperMHP/GUPNet)
- MonoFlex: single GPU, batch size 8, tested on PyTorch 1.4 / CUDA 10.1. DCNv2 is built from models/backbone/DCNv2 via make.sh. Multi-GPU is marked untested. The README notes noticeable run-to-run variation. — [repo](https://github.com/zhangyp15/MonoFlex)
- MonoCD: single GPU, batch size 8. Python 3.7. Torch 1.4.0+cu101 recommended for best reproduction; 1.13.0+cu117 works "but may lose some performance". Builds DCNv2 via make.sh, and suggests alternative forks if the build fails. The Horizon Heatmap needs a separate road-plane download. — [repo](https://github.com/dragonfly606/MonoCD)
- MonoDETR: Python 3.8, torch 1.9.0+cu111, compiled deformable-attention ops (lib/models/monodetr/ops/make.sh). Settings live in configs/monodetr.yaml. The authors note about ±1 AP3D variance from training randomness. — [repo](https://github.com/ZrrSkywalker/MonoDETR)
- MonoDGP: same stack as MonoDETR (Python 3.8, torch 1.9.0+cu111, ops/make.sh). tools/test_runtime.py is provided for timing. — [repo](https://github.com/PuFanqi23/MonoDGP)
- MonoPRIO: Python 3.10, PyTorch 2.10.0, torchvision 0.25.0, cu130 index in the example. Compiled deformable-attention op via make.sh. No mmcv. CLIP is needed only when generating priors locally. — [repo](https://github.com/bigggs/MonoPRIO)
- MonoCLUE: Python 3.8, torch 2.4.1 (cu121), compiled ops, plus the SAM ViT-H checkpoint. — [repo](https://github.com/SungHunYang/MonoCLUE)
- MonoCon: config name monocon_dla34_200e_kitti.py gives 200 epochs. Single GPU. Requires old mmcv-full 1.3.1, mmdet 2.11.0, mmdet3d 0.14.0, PyTorch 1.5.1. The README warns that newer mmdet/mmdet3d are incompatible. — [repo](https://github.com/Xianpeng919/MonoCon)
- GUPNet++: mmcv-full 1.6.0, mmdet 2.24.0, 4-GPU recipe for KITTI. — [repo](https://github.com/SuperMHP/GUPNet_Plus)
- DEVIANT: tested on an A100 with Python 3.7, PyTorch 1.10, CUDA 11.3. Evaluation needs a C++ KITTI devkit built with OpenBLAS, Boost and gfortran. — [repo](https://github.com/abhi1kumar/DEVIANT)
- SMOKE: 4 GPUs, total batch size 32. Single-GPU command is also given. Built with `python setup.py build develop`. Tested on PyTorch 1.3.1 / CUDA 10.0. — [repo](https://github.com/lzccccc/SMOKE)
- MonoLSS: Python 3.7, torch 1.3.1, torchvision 0.4.2. — [repo](https://github.com/Traffic-X/MonoLSS)
- None of the fetched READMEs list GPU memory or wall-clock training time.
- Blackwell facts. PyTorch binaries built with CUDA 12.8 or newer are required to run on Blackwell (sm_120), per a PyTorch forum reply. — [PyTorch forum](https://discuss.pytorch.org/t/nvidia-geforce-rtx-5090-with-cuda-capability-sm-120-is-not-compatible-with-the-current-pytorch-installation/216518). A working Blackwell setup reported TORCH_CUDA_ARCH_LIST="12.0" with a cu128 PyTorch 2.9 build. — [vLLM forum](https://discuss.vllm.ai/t/vllm-on-rtx5090-working-gpu-setup-with-torch-2-9-0-cu128/1492). Other custom extensions have hit build problems: flash-attn with arch 120 (nvcc crash on backward kernels) — [issue](https://github.com/Dao-AILab/flash-attention/issues/2361); pytorch_scatter on an RTX 5070 — [forum](https://discuss.pytorch.org/t/urgent-help-needed-compiling-pytorch-scatter-for-rtx-5070-in-comfyui-std-ambiguous-symbol-error/222742)
- I found no GitHub issue specifically about DCNv2 or MonoDETR deformable ops on RTX 50 / sm_120. The search returned only general Blackwell threads.

### Inferences
- Any repo pinned to torch 1.x cannot run on a 5060 Ti at all. The torch 1.x code must be ported to torch >= 2.7 first, which is a porting task, not a plain install.
- The DCNv2 repos use the legacy THC / `THCState` extension API that was removed in recent PyTorch. Expect that to break the build on torch >= 2.x regardless of GPU. This is from my knowledge of the DCNv2 extension, not from a fetched source [UNVERIFIED]. The usual fix is replacing it with `torchvision.ops.deform_conv2d`, or the maintained DCNv2 forks.
- MonoDETR-lineage ops use a small CUDA kernel (MultiScaleDeformableAttention) that is the same as Deformable-DETR's. These have been ported to modern PyTorch widely, but I have not confirmed it for this repo. MonoPRIO already targets torch 2.10 / cu130, which is the strongest sign that this lineage builds on current toolchains.
- Windows adds risk: nvcc plus MSVC builds of these ops are harder than on Linux. Using WSL2 or Linux is likely safer [UNVERIFIED].
- Fallback for the deformable op: PyTorch-native `F.grid_sample` implementation of multi-scale deformable attention (exists in Deformable-DETR as a CPU/reference path) [UNVERIFIED for these repos].

### Gaps
- Epoch counts, batch sizes and training time for MonoDLE, GUPNet, MonoDETR, MonoDGP, MonoPRIO, MonoCLUE. Must be read from the config yaml files.
- GPU memory for any method.
- Whether any candidate needs LiDAR or depth maps. Only README text was read. MonoDETR's README says it uses no additional depth supervision, but its depth predictor is supervised by a foreground depth map. Where that map comes from was not checked [UNVERIFIED]. MonoCD's Horizon Heatmap needs road planes, which are KITTI-provided files, not extra data.
- Whether the road-plane files (needed by MonoCD) exist for all of the user's split.

## 3. Classes supported

### Takeaway
GUPNet, SMOKE, MonoLSS and MonoPRIO train Car, Pedestrian and Cyclist. The others are Car-centric in their reported results, but classes are mostly not stated in the README.

### Cited Findings
- GUPNet: Car, Pedestrian, Cyclist, multi-category training by default; the README says single-category training can give higher Car AP. — [repo](https://github.com/SuperMHP/GUPNet)
- SMOKE: Car, Pedestrian, Cyclist. — [repo](https://github.com/lzccccc/SMOKE)
- MonoLSS: Car, Cyclist, Pedestrian. — [repo](https://github.com/Traffic-X/MonoLSS)
- MonoPRIO: Pedestrian, Car, Cyclist in one unified model, plus a Car-only model. — [repo](https://github.com/bigggs/MonoPRIO)
- DEVIANT's README points to a "kitti-cars" leaderboard, so it is likely Car-only. This is an inference from a link name. — [repo](https://github.com/abhi1kumar/DEVIANT)

### Inferences
- MonoDLE, MonoFlex, MonoCD, MonoDETR, MonoDGP, MonoCon and MonoCLUE are listed in the paper literature as Car (MonoDLE and MonoFlex have Ped/Cyc results in the paper, from my memory [UNVERIFIED]). Check the config class list before committing.
- If the distance task needs Pedestrian and Cyclist, GUPNet and MonoPRIO are the natural choices.

### Gaps
- Class lists for MonoDLE, MonoFlex, MonoCD, MonoDETR, MonoDGP, MonoCon, MonoCLUE, DEVIANT. Not stated in READMEs.

## 4. Reported depth/location error and AP3D (context)

### Takeaway
Only MonoDLE's paper analyses localization error. Its abstract names localization error as the vital factor limiting monocular 3D detection, but I could not retrieve the distance-bucketed numbers (the CVF PDF returned 403). AP3D numbers are available for most methods.

### Cited Findings
- MonoDLE: the README says the paper's diagnosis experiments identify localization error as the main limit. Car AP40 (val, Easy/Mod/Hard): paper 17.45 / 13.66 / 11.68; repo reproduction 17.94 / 13.72 / 12.10. — [repo](https://github.com/xinzhuma/monodle)
- GUPNet Car val AP@0.7: paper 22.76 / 16.46 / 13.72; released checkpoint 23.19 / 16.23 / 13.57. Pedestrian and Cyclist val (released checkpoint, IoU 0.5): 11.29 / 7.05 / 6.36 and 9.49 / 5.01 / 4.14. — [repo](https://github.com/SuperMHP/GUPNet)
- MonoFlex Car AP40 (baseline row in MonoCD table): 23.64 / 17.51 / 14.83. — [MonoCD repo](https://github.com/dragonfly606/MonoCD)
- MonoCD: paper 24.22 / 18.27 / 15.42; reproduced 25.99 / 19.12 / 16.03. — [repo](https://github.com/dragonfly606/MonoCD)
- MonoCon: paper AP40 26.33 / 19.03 / 16.00; average of 5 reproductions 25.74 / 18.92 / 16.00. The paper reports 40 FPS (README says tested on RTX 2080 Ti). — [repo](https://github.com/Xianpeng919/MonoCon)
- DEVIANT val AP40@0.7: 24.63 / 16.54 / 14.52 against GUP Net 21.10 / 15.48 / 12.88 in the same table. KITTI test: 21.88 / 14.46 / 11.89. — [repo](https://github.com/abhi1kumar/DEVIANT)
- MonoDETR val AP3D R40: paper 28.84 / 20.61 / 16.38; three repo runs range roughly 27.6-29.4 Easy, 20.1-20.8 Mod. — [repo](https://github.com/ZrrSkywalker/MonoDETR)
- MonoDGP val AP3D R40: paper 30.76 / 22.34 / 19.01; KITTI test (trainval checkpoint) 26.12 / 18.87 / 16.79. — [repo](https://github.com/PuFanqi23/MonoDGP)
- MonoCLUE val AP3D R40: 33.74 / 24.11 / 20.59 (the README table also has a second, unlabeled row). — [repo](https://github.com/SungHunYang/MonoCLUE)
- MonoPRIO val Car (median of 5 seeds): 30.41 / 21.86 / 18.97. Pedestrian 12.41 / 9.36 / 7.33. Cyclist 12.40 / 5.99 / 5.90. Test Car unified: 26.83 / 18.93 / 16.25. — [repo](https://github.com/bigggs/MonoPRIO)
- SMOKE README table (3D AP, test, Car): 14.17 / 9.88 / 8.63. — [repo](https://github.com/lzccccc/SMOKE)
- CaDDN (CVPR 2021) uses a depth-distribution BEV pipeline; its abstract claims first place among published monocular methods on KITTI at the time. It is the LiDAR-supervised depth-bin family. — [arXiv](https://arxiv.org/abs/2103.01100)
- None of the fetched sources report AbsRel or per-distance depth error for any method. A comparison with the team's AbsRel ~0.07-0.09 therefore cannot be made from published numbers.

### Inferences
- Metrics differ between rows (AP40 vs AP3D|R40, val vs test, IoU 0.7 vs 0.5); do not compare across rows without checking. They are not comparable to the team's distance AbsRel.
- AP3D at IoU 0.7 is dominated by depth error. A model with good AP3D should have decent depth, but the team must measure AbsRel directly on its own split. Mod-class val AP of ~20 means many boxes miss IoU 0.7, which is consistent with larger depth errors at long range [inference, not measured].

### Gaps
- MonoDLE Table/Figure of location error vs distance (CVF PDF returned 403; try arXiv 2103.01100 is CaDDN, so the MonoDLE arXiv id is a different number that I did not retrieve).
- Any depth-error-by-distance table for MonoDETR, MonoDGP, MonoCD, GUPNet.
- Verified leaderboard ranking as of Nov 2026 (search results offered only self-reported claims).

## 5. Inference speed

### Takeaway
Few READMEs state speed. All DETR-style and CenterNet-style models are probably real-time-class on a modern GPU, but only a handful of numbers were found.

### Cited Findings
- SMOKE: about 30 ms on a TITAN Xp. — [repo](https://github.com/lzccccc/SMOKE)
- MonoCon: paper reports 40 FPS, tested on a 2080 Ti. — [repo](https://github.com/Xianpeng919/MonoCon)
- MonoDGP and MonoPRIO: no speed numbers, but both ship tools/test_runtime.py to measure it. — [MonoDGP](https://github.com/PuFanqi23/MonoDGP), [MonoPRIO](https://github.com/bigggs/MonoPRIO)
- LeAD-M3D: up to 3.6x faster than prior high-accuracy models (no code). — [arXiv](https://arxiv.org/abs/2512.05663)

### Inferences
- Speed is not a deciding factor for an offline distance study; accuracy and buildability are.

### Gaps
- Speed for MonoDLE, GUPNet, MonoFlex, MonoCD, MonoDETR, DEVIANT, MonoCLUE.

## 6. Recommendation and risks

### Takeaway
Retrain MonoDGP or MonoPRIO (DETR family, one shared codebase, plain train.sh + yaml) as the primary strong method, and MonoDLE or GUPNet as the simple, well-understood CenterNet-style baseline. Avoid mmdet3d-0.14 repos (MonoCon, GUPNet++) and DCNv2 repos unless you are willing to port them.

### Cited Findings
- MonoPRIO is the only fetched repo that targets a modern stack (PyTorch 2.10, Python 3.10, cu130). It also covers Car/Ped/Cyclist. — [repo](https://github.com/bigggs/MonoPRIO)
- MonoDGP and MonoDETR have the same structure with an older torch 1.9 pin. They report val Car AP3D R40 of ~22.3 and ~20.6 Moderate. — [MonoDGP](https://github.com/PuFanqi23/MonoDGP), [MonoDETR](https://github.com/ZrrSkywalker/MonoDETR)
- MonoCD, MonoFlex and MonoCon pin torch 1.4-1.5 era stacks. — [MonoCD](https://github.com/dragonfly606/MonoCD), [MonoCon](https://github.com/Xianpeng919/MonoCon)
- The MonoDETR-lineage READMEs themselves note about ±1 AP3D run-to-run variance. — [MonoDETR](https://github.com/ZrrSkywalker/MonoDETR)

### Inferences
- Primary pick: MonoDGP or MonoPRIO. MonoPRIO has the best build story and multi-class support; MonoDGP is a CVPR 2025 method with a documented trainval recipe. A cheap first step is to try the MonoPRIO environment on the 5060 Ti and, if the op builds, run MonoDGP in the same environment (they share the op; code differences are small) [untested].
- Secondary pick: MonoDLE (simple CenterNet + DLA34; its paper is specifically about localization error, which matches the task). The risk is its torch 1.1 pin and a DLA-with-DCN backbone, which needs porting [UNVERIFIED that it uses DCN; DLA34 in CenterNet-style code usually does].
- How to get nearest-face Z: take the predicted 3D box centre, dims and yaw, compute the face of the box nearest the camera along Z. The headline risk is that yaw errors move the nearest face, so check the error on nearest-face Z separately from centre Z.
- Main risks:
  1. Build or port on sm_120 (torch 1.x pins, DCNv2 or deformable ops). Budget time for it.
  2. Training on D1 (6,057 imgs) is bigger than the usual 3,712 train split. Hyperparameters (epochs, LR schedule) tuned for 3,712 may need retuning. Published AP was not tested on larger or different-day splits.
  3. Distance generalisation across days (domain shift) is not measured by any paper; AP numbers do not show it.
  4. Run-to-run variance of about ±1 AP means need multiple seeds for a fair comparison.
  5. MonoCLUE needs SAM labels (extra pretrained model), and MonoLSS/MonoCLUE have unclear licenses.
  6. Only Car labels may be supported by several repos if the distance study covers Ped/Cyc.
  7. Public checkpoints are trained on the mixed-day 3,712 split and so must not be used (leakage), as in the brief.

### Gaps
- Nothing here has been built or run; every build claim is untested.
- Official KITTI leaderboard was not consulted, so "SOTA" claims for 2025-2026 methods are self-reported.
- MonoIA, Mono3DV, MonoDiff, MonoUNI repos were not examined in detail.
