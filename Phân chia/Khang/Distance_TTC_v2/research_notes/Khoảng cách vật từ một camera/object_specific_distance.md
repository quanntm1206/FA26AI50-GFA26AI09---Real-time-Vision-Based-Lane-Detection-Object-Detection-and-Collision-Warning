# Object-specific monocular distance estimation on KITTI (2018-2026)

Research date: 2026-11-10. Scope: per-object distance regression from image/ROI features (not 3D detection, not dense depth).

## Q1. Which candidate methods exist, with venue / peer-review status and quality indicator?

### Takeaway
DistFormer (CVIU, 2025) is the only candidate with a KITTI protocol, peer-reviewed venue, MIT-licensed code and published training recipe. Zhu & Fang (ICCV 2019) is the canonical ROI-pooling baseline but has no public code. R4D (ICLR 2022) needs reference objects with known distance (LiDAR detector), so it is a different problem setting. Dist-YOLO and Davydov et al. are peer-reviewed but lower-tier and use their own protocols.

### Cited Findings
- Zhu & Fang, "Learning Object-Specific Distance From a Monocular Image", ICCV 2019, pp. 3839-3848, DOI 10.1109/ICCV.2019.00394; arXiv 1909.04182 — [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Zhu_Learning_Object-Specific_Distance_From_a_Monocular_Image_ICCV_2019_paper.html), [mlanthology](https://mlanthology.org/iccv/2019/zhu2019iccv-learning/). ICCV is a top-tier peer-reviewed conference (general knowledge; no metric looked up).
- DistFormer: arXiv 2401.03191 v1 Jan 2024 (titled "DistFormer: Enhancing Local and Global Features for Monocular Per-Object Distance Estimation"); v2 Feb 2025 retitled "Monocular Per-Object Distance Estimation with Masked Object Modeling", published in Computer Vision and Image Understanding (CVIU), Elsevier, article S1077314225000268 — [arXiv abs](https://arxiv.org/abs/2401.03191), [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1077314225000268), [arXiv HTML v2](https://arxiv.org/html/2401.03191v2). Authors from Univ. of Modena and Reggio Emilia (A. Panariello et al.) — [search summary of arXiv](https://arxiv.org/abs/2401.03191v1).
- CVIU quality indicators are inconsistent across aggregators; none is an official source: JCR IF ~3.5 (2024) / 3.6; WoS quartile Q2 (LetPub); CiteScore ~9.4-9.9 with Q1 in Signal Processing/Software — [journalmetrics](https://www.journalmetrics.org/journal/computer-vision-and-image-understanding), [LetPub](https://www.letpub.com/journal-selector/journal/1998), [Peeref](https://www.peeref.com/journals/1998/computer-vision-and-image-understanding), [Editage](https://www.editage.com/journal/computer-vision-and-image-understanding/). UNVERIFIED against Clarivate/Scopus/SCImago directly; do not quote a quartile in the report without checking scimagojr.com.
- R4D: ICLR 2022 (poster), Waymo authors; arXiv 2206.04831 — [ICLR page](https://iclr.cc/virtual/2022/poster/6625), [arXiv](https://arxiv.org/pdf/2206.04831).
- Dist-YOLO: Vajgl, Hurtik, Nejezchleba, Applied Sciences (MDPI) 2022, 12(3):1354 — [DOI](https://doi.org/10.3390%2Fapp12031354), [MDPI](https://mdpi.com/2076-3417/12/3/1354). Journal quartile UNVERIFIED.
- Davydov et al., "Supervised Object-Specific Distance Estimation from Monocular Images for Autonomous Driving", Sensors (MDPI), Nov 2022: lightweight CNN, 7 road-agent classes on KITTI, reports 15% lower weighted MAE than Monodepth2; GT = mean of LiDAR points inside each box — [PMC9693490 via search summary](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9693490/), [DOAJ](https://doaj.org/article/11cf5604c2bc4d46ac7d6a5cf4837fa9). Full text could not be fetched (PMC bot check); details beyond the search snippet are unverified.
- A 2026 Sensors paper, "A Unified Evaluation Protocol and Late-Fusion System for Monocular Per-Object Distance Estimation in Indoor Scenes" (DOI 10.3390/s26165013), cites DistFormer but is indoor-only, not KITTI — [DOI](https://doi.org/10.3390/s26165013), [PMC13517645](https://pmc.ncbi.nlm.nih.gov/articles/PMC13517645/) (only seen via search snippet; page not readable).
- Searches found no 2025-2026 KITTI per-object paper reporting a win over DistFormer — [search result list](https://arxiv.org/html/2401.03191) (absence of evidence from 2 web searches, not exhaustive).

### Inferences
- DistFormer is currently the de facto SOTA reference for this exact task; any comparator set should include it.
- MonoDistance, DDEM, "vision-language distance", Kumar et al. and IEEE T-ITS/IV/ITSC works were NOT located by my searches; I cannot confirm they exist in the form named.

### Gaps
- No verified hits for MonoDistance, DDEM, Kumar et al., VLM-based per-object distance, or T-ITS/IV/ITSC 2023-2026 papers. Needs targeted IEEE Xplore / Semantic Scholar citation trail on DistFormer and Zhu & Fang ("cited by").
- Official CVIU 2024/2025 quartile not verified.

## Q2. Mechanism, inputs, and supervision requirements

### Takeaway
All three main ROI-based methods take RGB + 2D boxes at inference; none needs GT class or 3D dimensions at inference. LiDAR is used only to build GT distance labels (and, for R4D, as reference distances at inference).

### Cited Findings
- Zhu & Fang: CNN (VGG16 or ResNet50) feature map, ROI pooling per box, 3-FC distance regressor with softplus, plus classifier (training only). Enhanced model adds a keypoint regressor and a projection loss (uses camera matrix in training only). Inference: image + 2D boxes, no camera parameters — [ar5iv](https://ar5iv.labs.arxiv.org/html/1909.04182).
- DistFormer: ConvNeXt-Base (ImageNet-22k) + FPN context encoder; RoIAlign 8x8 per object; local encoder = last 6 layers of ViT-B/16; 2-layer global ViT across objects; MLP head outputs Gaussian (mean/variance) trained with Gaussian NLL; masked object modeling (50% masking, 2-layer decoder) as auxiliary loss, L = alpha*L_MoM + L_GNLL. Inference input: RGB + 2D boxes; no GT class, no 3D dims; LiDAR only for GT — [arXiv HTML v2](https://arxiv.org/html/2401.03191v2).
- R4D: ResNet-50 + ROIAlign for target, reference and union embeddings; graph with attention (VectorNet-style) over references; inputs RGB + 2D boxes of target and references, plus reference distances from a LiDAR 3D detector (geo-distance embedding). Can run with zero references — [ar5iv R4D](https://ar5iv.labs.arxiv.org/html/2206.04831). This needs a LiDAR detector at test time, violating our camera-only setting unless references come from the same model.
- Dist-YOLO: distance added to YOLO prediction vectors and loss, shares backbone with box regression; labels from LiDAR — [MDPI summary via search](https://doi.org/10.3390%2Fapp12031354). Search-result wording only; "distance head" phrase not confirmed.

### Inferences
- Zhu & Fang and DistFormer match our camera-only, box-input setting. Both are appearance/context-driven (different mechanism from our box-size/geometry methods).
- DistFormer's global ViT across objects adds scene-context cues absent from all our existing baselines.

### Gaps
- Dist-YOLO input requirements and full architecture details not read from primary text.

## Q3. Code, license, dependencies

### Takeaway
Only DistFormer has public code (MIT). Zhu & Fang and R4D have no located implementation.

### Cited Findings
- DistFormer repo https://github.com/apanariello4/DistFormer: MIT license (sidebar), README marks "Work in Progress", has `trainers/`, `models/`, `main.py`, `scripts/` (kitti.sh, nuscenes.sh, motsynth.sh) and `requirements.txt`; `DATASET.md` "to be added"; 5 commits; no pretrained weights mentioned; last commit date not shown — fetched page of [GitHub repo](https://github.com/apanariello4/DistFormer). Contents of requirements.txt and training completeness NOT verified (page summary only; the training-code claim is inferred from folder names).
- Zhu & Fang: paper text does not mention code or weights; no GitHub/unofficial implementation found; one aggregator says authors have not listed code — [ar5iv](https://ar5iv.labs.arxiv.org/html/1909.04182), [CatalyzeX](https://www.catalyzex.com/paper/arxiv:1909.04182/code). Authors host a KITTI distance dataset page and annotation-calculation code, academic-research-only license — [dataset page](https://jingzzzzz.github.io/datasets/distance-dataset). Link contents not opened beyond search snippet.
- R4D: paper does not mention releasing code; Waymo Long-Range Labels release described as an intention — [ar5iv R4D](https://ar5iv.labs.arxiv.org/html/2206.04831).

### Inferences
- Zhu & Fang is cheap to re-implement (ResNet/VGG + torchvision `roi_align` + MLP), so lack of code is not blocking.

### Gaps
- DistFormer dependency versions (torch, mmdet/YOLOX) and whether it runs on RTX 5060 Ti (Blackwell, needs recent CUDA/PyTorch) unverified; must test.
- Did not check GitHub issues for reproducibility problems.

## Q4. Reported KITTI numbers and evaluation protocol vs ours

### Takeaway
Published numbers use the 3712/3768 train/val image split with GT = 10th-percentile depth of LiDAR points inside the 3D box, which differs from our day-based split and nearest-face GT. Numbers are not directly comparable; retraining under our protocol is required.

### Cited Findings
- Protocol (Zhu & Fang, reused by DistFormer): KITTI train split 1:1, 3712 train images (23,841 objects) / 3768 val images (25,052 objects), per Chen et al. / MV3D; GT: LiDAR points inside 3D box sorted by depth, take n = 0.1 x #points; distances 0-80 m on KITTI — [ar5iv Zhu&Fang](https://ar5iv.labs.arxiv.org/html/1909.04182), [DistFormer HTML](https://arxiv.org/html/2401.03191v2). DistFormer removes DontCare and negative distances.
- Zhu & Fang own table (KITTI val, class-averaged): Base VGG16 AbsRel 0.311, RMSE 7.28, d1 0.587; Enhanced VGG16 AbsRel 0.251, RMSE 6.87, d1 0.629; ResNet50 enhanced AbsRel 0.271, RMSE 8.17, d1 0.550; IPM AbsRel 0.390 / RMSE 78.9; SVR AbsRel 1.472 / RMSE 24.2 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1909.04182).
- DistFormer table 3 (KITTI, All classes; ABS = AbsRel, d<1.25 = d1): DistFormer+MoM AbsRel 10.39%, SqRel 0.32, RMSE 2.95, d1 93.67%; no-MoM 10.61% / 0.34 / 3.17 / 93.43%; ResNet-50 variant 11.40% / 0.39 / 3.42 / 91.98%; DisNet 25.30% / 1.81 / 6.92 / 69.83%; Zhu&Fang 54.10% / 5.55 / 8.74 / 48.60%; Zhu&Fang+classifier 25.10% / 1.84 / 6.87 / 62.90%; Depth Anything V2-L 27.22% / 2.32 / 5.65 / 74.33%; IPM 39.00%; SVR 147.2% — [DistFormer HTML v2](https://arxiv.org/html/2401.03191v2).
- Discrepancy: DistFormer's Zhu&Fang reproduction (AbsRel 54.1%, RMSE 8.74) differs from Zhu & Fang's own reported best (AbsRel 25.1%, RMSE 6.87); the latter matches the "+classifier" row. DistFormer's "-57% RMSE" headline is vs DisNet (6.92 -> 2.95) — same source. Treat the original-paper number as the fair reference for Zhu & Fang.
- A critique notes that DistFormer-related comparisons may use GT-box-derived reference depth rather than predicted boxes, so protocol must be matched (search-snippet only, weak) — [search result](https://arxiv.org/html/2401.03191).
- R4D Pseudo Long-Range KITTI (vehicles beyond 40 m with LiDAR truncated; 2,181 train / 2,340 val images): R4D AbsRel 7.5%, RMSE 6.8; Zhu&Fang 8.7% / 7.7; SVR 10.2% / 9.5; DisNet 10.6% / 10.4 — [ar5iv R4D](https://ar5iv.labs.arxiv.org/html/2206.04831). Not comparable to the other tables (long range only, different split).
- Dist-YOLO: mean relative error 11% over 8 KITTI classes, 0-150 m; class-agnostic variant mean absolute error 2.5 m; 45 FPS — [MDPI summary](https://doi.org/10.3390%2Fapp12031354). Own protocol, not detail-checked.
- Differences from ours: (a) split by day (D1/D2+D4/D3) vs random-ish image halves where adjacent frames of the same drive leak between train and val (our inference, from the 3712/3768 split description); (b) GT nearest-face longitudinal vs 10th-percentile LiDAR depth (radial/Z depth of a point, not box face); (c) 6k train images vs 3.7k; (d) DistFormer uses GT boxes at test time on KITTI (detector evaluated separately with YOLOX).

### Inferences
- The 3712/3768 split likely overstates generalization relative to day-held-out D3; expect the learned-appearance models to degrade more than geometric ones under day shift (hypothesis, to test).
- Depth Anything V2-L is already a baseline in DistFormer's table (AbsRel 27.2%), consistent with our existing DA-V2 Metric comparator.

### Gaps
- Zhu & Fang CVF PDF could not be parsed; the table above comes from the ar5iv HTML of the same arXiv paper.
- No 2025-2026 independent KITTI re-evaluation of DistFormer found.

## Q5. Training cost on one 16 GB GPU

### Takeaway
Both feasible on an RTX 5060 Ti 16 GB. DistFormer was trained on a single 2080 Ti (11 GB) in ~6 h.

### Cited Findings
- DistFormer on KITTI: one NVIDIA 2080 Ti, ~6 h with early stopping, batch size 4, AdamW lr 5e-5 cosine, weight decay 2e-5, alpha=20, ConvNeXt-Base, input 375x1242, distance-loss delay 20 epochs + warmup 10 — [DistFormer HTML v2](https://arxiv.org/html/2401.03191v2).
- Zhu & Fang: 20 epochs, batch size 1, Adam beta 0.5, lr 1e-3 decayed after epoch 10, flip augmentation, PyTorch, Tesla K80; inference ~16 ms/img (VGG16) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1909.04182).
- R4D KITTI: 150 epochs, lr 0.005 cosine; Waymo training used 8-core TPU batch 32 — [ar5iv R4D](https://ar5iv.labs.arxiv.org/html/2206.04831).

### Inferences
- With ~6k images the DistFormer recipe should take on the order of hours (4-10 h guess scaled from 6 h at ~3.7k images; not measured).
- Memory at 375x1242 with ConvNeXt-Base batch 4 fit in 11 GB, so 16 GB is ample.

### Gaps
- Not tested on Blackwell (5060 Ti) toolchain.

## Q6. Recommendation

### Takeaway
Pick (1) DistFormer as the strong, different-mechanism comparator (official code, MIT), and (2) a faithful Zhu & Fang re-implementation as the classic appearance-ROI baseline. Skip R4D (needs LiDAR references) and Dist-YOLO (couples with a detector, 8-class own protocol).

### Cited Findings
- (Sources as above.) DistFormer: [repo](https://github.com/apanariello4/DistFormer), [paper](https://arxiv.org/html/2401.03191v2). Zhu & Fang: [paper](https://ar5iv.labs.arxiv.org/html/1909.04182).

### Inferences
- Implementation plan, DistFormer: clone repo, write a KITTI loader that emits our D1/D2+D4/D3 splits with our nearest-face GT (replace its 10th-percentile LiDAR GT; keep a second run with their GT to reproduce ~AbsRel 10% sanity check on the original 3712/3768 split). Train with GT boxes in (matched to our other box-based methods), report with detector boxes too. Ablate MoM off (their no-MoM is only 0.2 pt worse) to cut cost. Pin ConvNeXt/ViT weights and record seeds.
- Implementation plan, Zhu & Fang (no code): torchvision ResNet-50 or VGG16 backbone (stride-16 feature map), `torchvision.ops.roi_align` (7x7) -> flatten -> 3 FC (e.g. 1024-512-1) + softplus; L1/smooth-L1 (check which loss paper uses; not extracted) on distance; optional keypoint branch + projection loss using the KITTI P2 matrix (training only, needs a 2D keypoint GT from the same LiDAR point; paper gains ~0.06 AbsRel from it). Hyperparameters from the paper above. Treat as "faithful re-implementation" and disclose it is unofficial.
- Scientific meaning: both learn from pixels/context, so they test whether appearance adds value over box geometry; keep input boxes identical across all methods and report on D3 only once.
- Risk: DistFormer repo is WIP with missing DATASET.md and no weights; budget time for data prep. If it fails, fallback is Zhu & Fang plus a ConvNeXt+RoIAlign variant.

### Gaps
- Exact loss function of Zhu & Fang not extracted; check CVF PDF/ar5iv section 3.
- DistFormer repo not cloned or run; runnability unverified.
