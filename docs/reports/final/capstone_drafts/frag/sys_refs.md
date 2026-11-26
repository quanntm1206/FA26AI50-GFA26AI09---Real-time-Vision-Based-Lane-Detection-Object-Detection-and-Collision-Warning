# sys references (ch3 + ch5)

Numbering follows the reference list of the 17/11 report (numbered in order of first citation), which ch3 already uses. Items cited by key are not in
that list; the orchestrator assigns their numbers when merging into `references.md`.

Origin codes: R1117 = `C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md` section "VIII. References";
REFMD = `E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md`; PROT = `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json`.

## Numbered (17/11 list)

| Id | Reference | Origin | Used in |
|---|---|---|---|
| [1] | E. Dagan, O. Mano, G. P. Stein, A. Shashua, "Forward collision warning with a single camera," Proc. IEEE Intelligent Vehicles Symposium (IV), 2004 | R1117 | ch3, ch5 (NAIVE baseline) |
| [2] | G. P. Stein, O. Mano, A. Shashua, "Vision-based ACC with a single camera: bounds on range and range rate accuracy," Proc. IEEE IV, 2003 | R1117 | ch3 |
| [4] | Z. Qin, H. Wang, X. Li, "Ultra fast structure-aware deep lane detection," ECCV 2020, arXiv:2004.11757 | R1117 | ch3 |
| [5] | L. Tabelini et al., "Keep your eyes on the lane: Real-time attention-guided lane detection," CVPR 2021, arXiv:2010.12035 | R1117 | ch3 |
| [6] | T. Zheng et al., "CLRNet: Cross layer refinement network for lane detection," CVPR 2022, arXiv:2203.10350 | R1117 | ch3 |
| [9] | A. Wang et al., "YOLOv10: Real-time end-to-end object detection," NeurIPS 2024, arXiv:2405.14458 | R1117 | ch3 |
| [10] | G. Jocher et al., Ultralytics YOLOv8 / YOLO11, ultralytics 8.4.171, https://docs.ultralytics.com/models/yolov8/ | R1117 | ch3 |
| [11] | T.-Y. Lin et al., "Microsoft COCO: Common objects in context," ECCV 2014, arXiv:1405.0312 | R1117 | ch3 |
| [12] | Y. Zhang et al., "ByteTrack: Multi-object tracking by associating every detection box," ECCV 2022, arXiv:2110.06864 | R1117 | ch3 |
| [13] | M. A. Haseeb et al., "DisNet: A novel method for distance estimation from monocular camera," IROS Workshop PPNIV, 2018 | R1117 | ch3 |
| [14] | F. Yu et al., "BDD100K: A diverse driving dataset for heterogeneous multitask learning," CVPR 2020, arXiv:1805.04687 | R1117 | ch3 |
| [18] | A. Gupta, P. Dollar, R. Girshick, "LVIS: A dataset for large vocabulary instance segmentation," CVPR 2019, arXiv:1908.03195 | R1117 | ch3 |
| [19] | K. He et al., "Deep residual learning for image recognition," CVPR 2016, arXiv:1512.03385 | R1117 | ch3 |
| [22] | ONNX Runtime, QNN Execution Provider, https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html (accessed 28/10/2026) | R1117 | ch3, ch5 |
| [27] | B. Efron, "Bootstrap methods: Another look at the jackknife," Annals of Statistics 7(1), 1-26, 1979 | R1117 | ch3 |
| [29] | J. Cohen, "A coefficient of agreement for nominal scales," Educ. Psychol. Meas. 20(1), 37-46, 1960 | R1117 | ch3 |
| [30] | E. B. Wilson, "Probable inference, the law of succession, and statistical inference," JASA 22(158), 209-212, 1927 | R1117 | ch3 |

## By key (ch3 and ch5)

| Key | Reference | Origin | Used in |
|---|---|---|---|
| [Qin2022] | Z. Qin et al., UFLDv2 (row-anchor lane detection), IEEE TPAMI, doi:10.1109/TPAMI.2022.3182097. The author list and title are not written in the sources; fill them from the DOI before printing | PROT#amendment_4b.candidates.C1 (DOI only) | ch3 |
| [Hoiem2006] | D. Hoiem, A. A. Efros, M. Hebert, "Putting Objects in Perspective," CVPR 2006, pp. 2137-2144, doi:10.1109/CVPR.2006.232 | REFMD line 55 | ch3 |
| [Aharon2022] | N. Aharon, R. Orfaig, B.-Z. Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking," arXiv:2206.14651, 2022 | REFMD line 35 | ch3 |
| [Bewley2016] | A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking," ICIP 2016, doi:10.1109/ICIP.2016.7533003 | `E:/wt_app_test/docs/reports/app/lane_stability_methods.md` line 25 | ch3 |
| [Kiefer2003] | Kiefer et al. (CAMP), Forward Collision Warning Requirements Project Final Report, NHTSA DOT HS 809 574, https://rosap.ntl.bts.gov/view/dot/34015 | REFMD line 84 | ch3 |
| [Parasuraman1997] | R. Parasuraman, P. A. Hancock, O. Olofinboba, "Alarm effectiveness in driver-centred collision-warning systems," Ergonomics, 1997 (no DOI in the source) | `E:/wt_app_test/docs/reports/app/research_framing_v1.md` line 93 | ch3 |
| [Jacob2018] | B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference," CVPR 2018, https://doi.org/10.1109/CVPR.2018.00286 | REFMD line 66 | ch5 |
| [Krishnamoorthi2018] | R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper," arXiv:1806.08342, 2018 | REFMD line 67 | ch5 |
| [NHTSA812360] | NHTSA DOT HS 812 360, Human Factors Design Guidance for Driver-Vehicle Interfaces, https://www.nhtsa.gov/sites/nhtsa.gov/files/documents/812360_humanfactorsdesignguidance.pdf | PROT#prototype_v2_alerts.sources | ch5 |
| [NHTSACWS] | NHTSA, Crash Warning System Interfaces: Human Factors Insights, https://www.nhtsa.gov/sites/nhtsa.gov/files/cws_hf_insights_task_5_final_rpt.pdf | PROT#prototype_v2_alerts.sources | ch5 |
| [IVBSS] | Crash Warning Interface Metrics, final report (IVBSS light-vehicle FCW alert: 50 ms pulses, 30 ms gaps, 700 ms bursts), https://rosap.ntl.bts.gov/view/dot/34565/dot_34565_DS1.pdf | PROT#prototype_v2_alerts.sources | ch5 |

Note: the three NHTSA / IVBSS documents are listed by the protocol with titles in parentheses and URLs; author and year fields are not in the source and are
left for the reference-list editor.
