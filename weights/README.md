# Model weights

The 12 models below are stored in this repository (added 2026-12-12 at the committee's request). The phone models sit in
the Android asset folder named in the last column, so the app builds as cloned; the PC-only `.pt` files sit in this
folder. The project Drive folder `ADAS/FA26AI50_submission/weights/` keeps the same files as a mirror. Check the sha256
before use (`sha256sum` or `Get-FileHash`).

| Model | File | sha256 | Thesis | Android asset folder |
|---|---|---|---|---|
| D-d detector (shipped) | `yolo11n_e5_544x960_fp16_dd.tflite` | `d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f` | §3.5, App. C.5.1, E | `app/src/proto/assets/models/` |
| UFLDv2 lane student (shipped) | `ufldv2s800_student_a13d2_qdq_u16_pc.onnx` | `71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301` | §3.5, App. C.5.1, E | `app/src/marking2/assets/models/` |
| CLRNet-R18 teacher (640x256) | `clrnet-r18-e5-640x256.onnx` | `3822a9bb6e6cabac428284ac58366ce3bebd55946b91bf3c0c08798b74f6f198` | §3.3, §5.1 | `app/src/proto/assets/models/` |
| CLRNet-R18 int8 backbone | `clrnet-r18.int8.backbone_neck.onnx` | `260e5e9b799cb4d7750aa8f32abca5f6536e0e1721dd66afaf77ad0238dab203` | App. C.3, E | `app/src/proto/assets/models/` |
| Line-type C16 | `marking_c16_ensemble.onnx` | `eecaadc6d4343e3b84df5c5561fce765ed1e12a2de4886235c1b3a994c2999cf` | §3.2, App. D | `app/src/proto/assets/models/` |
| D1 teacher, YOLOv8s 960 | `d1_rfs_best.pt` | `f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89` | §3.3, §4.1 | PC only |
| D4-7c fold A seed 17 | `D4-7c_foldA_seed17.pt` | `e9c86e27d9d123ee910dbe6d53a270eac85b0754002ae40819495fc185b980c0` | §3.3, §4.1, App. C | PC only |
| D4-7c fold A seed 29 | `D4-7c_foldA_seed29.pt` | `093bdb1751e69e0e4cb6dd243169a6350bf1e35e90a0bff2dcafb8f2abbac4ce` | §3.3, §4.1, App. C | PC only |
| D4-7c fold A seed 43 | `D4-7c_foldA_seed43.pt` | `3fdcc3d8deaa81e5f9ace444c8a3e177af9649dbcbb7aea81b389439ac72744b` | §3.3, §4.1, App. C | PC only |
| D4-7c fold B seed 17 | `D4-7c_foldB_seed17.pt` | `1d93bf1644898de290817b14da95facaa1de3b08ca9504a784c2c1d49b85db11` | §3.3, §4.1, App. C | PC only |
| D4-7c fold B seed 29 | `D4-7c_foldB_seed29.pt` | `33a435343f492db60fb4ca76d5e0a0cec63e1b37aa42144d6a063ddf15a14450` | §3.3, §4.1, App. C | PC only |
| D4-7c fold B seed 43 | `D4-7c_foldB_seed43.pt` | `aa61fbbd11fc7155f9a65832cc08d1444aeb65af0577869499a0259c415127d3` | §3.3, §4.1, App. C | PC only |

Range and TTC parameters are small text files and are already in `apps/android/app/src/proto/assets/`
(`depth_ttc_v1.json`, `size_prior_v1.json`, `d5_v13.json`, `safe_gap_rule_v2.json`).

Other app variants and bench modes use more files, listed in `apps/android/MODELS_SHA256.json`
(installer: `python scripts/phone/install_proto_models.py --from <folder>`).

The weights are derived from third-party architectures, pretrained weights and datasets; their terms apply
(see [`../THIRD_PARTY.md`](../THIRD_PARTY.md)).
