"""Numbered references: (short label for slide footers, full citation)."""
REFS = {
    1: ("Nace.AI 2026 Drex", "Nace.AI (2026-11-11). Introducing Drex for Document Processing. https://www.nace.ai/blog/introducing-drex-for-document-processing"),
    2: ("H2O-Lightning-4B 模型卡", "H2O.ai (2026). H2O-Lightning-4B model card, serve_config.json, h2o_lightning_shim.py (rev 659fc41). https://huggingface.co/h2oai/h2o-lightning-4b"),
    3: ("Qwen3.5 2026", "Qwen Team (2026-02). Qwen3.5: Towards Native Multimodal Agents. https://qwen.ai/blog?id=qwen3.5；Qwen3.5-4B 模型卡與 config.json；transformers 5.23 modeling_qwen3_5.py"),
    4: ("Qwen3-VL 2025", "Qwen Team (2025). Qwen3-VL Technical Report. arXiv:2511.21631"),
    5: ("Gated DeltaNet 2025", "Yang, S., Kautz, J., Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR 2025. arXiv:2412.06464"),
    6: ("Gated Attention 2025", "Qiu, Z. et al. (2025). Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. NeurIPS 2025. arXiv:2505.06708"),
    7: ("Transformer 2017", "Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS 2017. arXiv:1706.03762"),
    8: ("ViT 2021", "Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021. arXiv:2010.11929"),
    9: ("Qwen2-VL 2024", "Wang, P. et al. (2024). Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution (M-RoPE). arXiv:2409.12191"),
    10: ("SwiGLU 2020", "Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202"),
    11: ("RMSNorm 2019", "Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS 2019. arXiv:1910.07467"),
    12: ("RoPE 2024", "Su, J. et al. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. Neurocomputing 568. arXiv:2104.09864"),
    13: ("GQA 2023", "Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023. arXiv:2305.13245"),
    14: ("PP-OCRv6 2026", "Zhang, Y. et al. (2026). PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks. arXiv:2606.13108"),
    15: ("PaddleOCR 3.0 2025", "Cui, C. et al. (2025). PaddleOCR 3.0 Technical Report. arXiv:2507.05595；PaddleOCR 3.7.0 / PaddleX 3.7.2（OCR.yaml 預設參數）"),
    16: ("DBNet 2020", "Liao, M. et al. (2020). Real-time Scene Text Detection with Differentiable Binarization. AAAI 2020. arXiv:1911.08947"),
    17: ("SVTR 2022", "Du, Y. et al. (2022). SVTR: Scene Text Recognition with a Single Visual Model. IJCAI 2022. arXiv:2205.00159"),
    18: ("CTC 2006", "Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist Temporal Classification. ICML 2006, pp. 369–376"),
    19: ("NRTR 2019", "Sheng, F., Chen, Z., Xu, B. (2019). NRTR: A No-Recurrence Sequence-to-Sequence Model for Scene Text Recognition. ICDAR 2019, pp. 781–786"),
    20: ("GTC 2020", "Hu, W. et al. (2020). GTC: Guided Training of CTC towards Efficient and Accurate Scene Text Recognition. AAAI 2020"),
    21: ("MetaFormer 2022", "Yu, W. et al. (2022). MetaFormer Is Actually What You Need for Vision. CVPR 2022, pp. 10819–10829"),
    22: ("RepVGG 2021", "Ding, X. et al. (2021). RepVGG: Making VGG-style ConvNets Great Again. CVPR 2021, pp. 13733–13742"),
    23: ("UniRepLKNet 2024", "Ding, X. et al. (2024). UniRepLKNet: A Universal Perception Large-Kernel ConvNet. CVPR 2024, pp. 5513–5524"),
    24: ("PP-LCNet 2021", "Cui, C. et al. (2021). PP-LCNet: A Lightweight CPU Convolutional Neural Network. arXiv:2109.15099"),
    25: ("SE-Net 2018", "Hu, J., Shen, L., Sun, G. (2018). Squeeze-and-Excitation Networks. CVPR 2018"),
    26: ("FUNSD 2019", "Jaume, G., Ekenel, H. K., Thiran, J.-P. (2019). FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents. ICDAR-OST 2019. arXiv:1905.13538"),
    27: ("MNIST 1998", "LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. Proc. IEEE 86(11)"),
    28: ("Levenshtein 1966", "Levenshtein, V. I. (1966). Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. Soviet Physics Doklady 10(8), 707–710"),
    29: ("Guo et al. 2017", "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML 2017. arXiv:1706.04599"),
    30: ("Naeini et al. 2015", "Naeini, M. P., Cooper, G., Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI 2015"),
    31: ("Brier 1950", "Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. Monthly Weather Review 78(1), 1–3"),
    32: ("Hanley & McNeil 1982", "Hanley, J. A., McNeil, B. J. (1982). The Meaning and Use of the Area under a ROC Curve. Radiology 143(1), 29–36"),
    33: ("CLAHE 1994", "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, pp. 474–485"),
    34: ("Serra 1982", "Serra, J. (1982). Image Analysis and Mathematical Morphology. Academic Press"),
    35: ("HSV 1978", "Smith, A. R. (1978). Color Gamut Transform Pairs. SIGGRAPH 1978, pp. 12–19"),
    36: ("Otsu 1979", "Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Trans. SMC 9(1), 62–66"),
    37: ("Zheng et al. 2024", "Zheng, C., Zhou, H., Meng, F., Zhou, J., Huang, M. (2024). Large Language Models Are Not Robust Multiple Choice Selectors. ICLR 2024. arXiv:2309.03882"),
    38: ("Pezeshkpour 2024", "Pezeshkpour, P., Hruschka, E. (2024). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. Findings of NAACL 2024. arXiv:2308.11483"),
    39: ("Geifman 2017 SGR", "Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS 2017. arXiv:1705.08500"),
    40: ("Clopper-Pearson 1934", "Clopper, C. J., Pearson, E. S. (1934). The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. Biometrika 26(4), 404–413"),
    41: ("McNemar 1947", "McNemar, Q. (1947). Note on the Sampling Error of the Difference between Correlated Proportions or Percentages. Psychometrika 12(2), 153–157"),
    42: ("Efron 1979", "Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. Annals of Statistics 7(1), 1–26"),
    43: ("Bonferroni (Dunn 1961)", "Dunn, O. J. (1961). Multiple Comparisons Among Means. JASA 56(293), 52–64"),
    44: ("Geifman 2019 AURC", "Geifman, Y., Uziel, G., El-Yaniv, R. (2019). Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. ICLR 2019. arXiv:1805.08206"),
    45: ("Lopresti & Zhou 1997", "Lopresti, D., Zhou, J. (1997). Using Consensus Sequence Voting to Correct OCR Errors. Computer Vision and Image Understanding 67(1), 39–47"),
    46: ("ROVER 1997", "Fiscus, J. G. (1997). A Post-Processing System to Yield Reduced Word Error Rates: Recognizer Output Voting Error Reduction (ROVER). IEEE ASRU 1997"),
    47: ("財政部統編檢核", "財政部財政資訊中心 (2021-12-22). 營利事業統一編號檢查碼邏輯修正說明（檢查碼由「可被 10 整除」改為「可被 5 整除」）；經電子發票平台文件轉引"),
    48: ("營業稅法 §10", "加值型及非加值型營業稅法 第 10 條（營業稅稅率 5%）。全國法規資料庫"),
    49: ("Python 語言參考", "Python Software Foundation. The Python Language Reference, §3.3.12 Special method lookup"),
    50: ("PaddleX 3.7.2 原始碼", "PaddleX 3.7.2（PyPI）：text_recognition/predictor.py:183；pipelines/ocr/pipeline.py:465–476"),
    51: ("Gemini 對話紀錄", "Gemini 對話紀錄（2026-11-19～20）：Phase 1–4 的設計、程式與當時的判讀；其中 JevBench、pplx-decider、Mammoth-1 等敘述未經本研究獨立查證"),
    52: ("HDM-4B 2026", "The Value of Thinking: Learning When to Reason in Hybrid Decision Models (HDM). arXiv:2611.16961（本研究只讀到二手報導）"),
    53: ("JevBench", "Benchmark Heaven. JevBench / ImageJevBench leaderboards（數字引自 [2] 模型卡）"),
    54: ("Cox 1958", "Cox, D. R. (1958). The Regression Analysis of Binary Sequences. JRSS-B 20(2), 215–242"),
    55: ("Keys 1981", "Keys, R. (1981). Cubic Convolution Interpolation for Digital Image Processing. IEEE TASSP 29(6), 1153–1160"),
    56: ("Vatti 1992", "Vatti, B. R. (1992). A Generic Solution to Polygon Clipping. Communications of the ACM 35(7), 56–63"),
    57: ("HF Transformers", "Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (System Demos)"),
    # ---- Phase 10–12（2026-11-23 ～ 28）
    58: ("OCRia-1 2026", "Rangapur, A., Jimeno Yepes, A., Bustamante, D., Dendumrongsup, N., Acosta, S. G., Doulcet, P.-L., Suo, S. (2026-10). "
                         "OCRia-1 Technical Report. arXiv:2611.00092；模型卡 https://huggingface.co/llamaindex/OCRia-1（rev 489f5fa）"),
    59: ("OCRia-nano-1 2026", "Markewich, L., Suo, S. (2026-11). OCRia-nano-1: Fast, Accurate CPU Parsing with 8.1M Parameters. LlamaIndex 技術報告；"
                              "LiteParse ocria-nano 1.0.0（ONNX Runtime 1.31.1）"),
    60: ("Nemotron 3.5 Parse 2026", "NVIDIA (2026-10-17). Nemotron 3.5 Parse 模型卡、config.json、hf_nemotron_parse_modeling.py（rev ea2e1fe）. "
                                    "https://huggingface.co/nvidia/Nemotron-3.5-Parse；NIM API 文件 https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-parse"),
    61: ("AM-RADIO 2024", "Ranzinger, M., Heinrich, G., Kautz, J., Molchanov, P. (2024). AM-RADIO: Agglomerative Vision Foundation Model — Reduce All "
                          "Domains Into One. CVPR 2024. arXiv:2312.06709（C-RADIOv4-SO400M 是後續版本，見 [60] 所連的模型頁）"),
    62: ("mBART 2020", "Liu, Y., Gu, J., Goyal, N., Li, X., Edunov, S., Ghazvininejad, M., Lewis, M., Zettlemoyer, L. (2020). Multilingual Denoising "
                       "Pre-training for Neural Machine Translation. TACL 8, 726–742. arXiv:2001.08210"),
    63: ("NaViT 2023", "Dehghani, M. et al. (2023). Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution. NeurIPS 2023. arXiv:2307.06304"),
    64: ("GRPO 2024", "Shao, Z., Wang, P., Zhu, Q. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models "
                      "（GRPO）. arXiv:2402.03300"),
    65: ("RLVR 2024", "Lambert, N. et al. (2024). Tülu 3: Pushing Frontiers in Open Language Model Post-Training（RLVR）. arXiv:2411.15124"),
    66: ("Speculative 2023", "Leviathan, Y., Kalman, M., Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding. ICML 2023. arXiv:2211.17192"),
    67: ("DFlash 2026", "Chen, J., Liang, Y., Liu, Z. (2026). DFlash: Block Diffusion for Flash Speculative Decoding. arXiv:2602.06036"),
    68: ("verl 2024", "Sheng, G. et al. (2024). HybridFlow: A Flexible and Efficient RLHF Framework（verl）. arXiv:2409.19256"),
    69: ("ParseBench 2026", "Zhang, B., Acosta, S. G., Carlson, P., Bron, S., Doulcet, P.-L., Ospina, D. B., Suo, S. (2026). ParseBench: A Document "
                            "Parsing Benchmark for AI Agents. arXiv:2604.08538"),
    70: ("NIM 評測集", "IndicVisionBench（10 種印度語言、876 頁）、MOSCAR（163 種語言 / 文字、8,111 頁合成印刷字）：依 [60] 的模型卡與 NIM 文件"),
    71: ("OpenRAIL-M", "Responsible AI Licenses (2023). AI Pubs Open RAIL-M License v0.1（OCRia-1 / OCRia-nano-1 的授權以此修改）"),
    72: ("OpenCC", "BYVoid 等. OpenCC: Open Chinese Convert（STCharacters 字典），Apache License 2.0. https://github.com/BYVoid/OpenCC"),
    73: ("財政部營業登記資料", "財政部財政資訊中心（2026-11-28 下載）。全國營業（稅籍）登記資料集 BGMOPEN1（1,716,468 筆；每日更新）。"
                          "https://eip.fia.gov.tw/data/BGMOPEN1.zip；政府資料開放授權條款－第 1 版"),
    74: ("統一發票使用辦法", "財政部。統一發票使用辦法（統一發票之種類與各聯用途：三聯式第一聯存根聯、第二聯扣抵聯、第三聯收執聯；"
                          "二聯式第一聯存根聯、第二聯收執聯）。全國法規資料庫"),
    75: ("Sellers 1980", "Sellers, P. H. (1980). The Theory and Computation of Evolutionary Distances: Pattern Recognition. Journal of Algorithms 1(4), 359–373"),
    76: ("Wagner & Fischer 1974", "Wagner, R. A., Fischer, M. J. (1974). The String-to-String Correction Problem. Journal of the ACM 21(1), 168–173"),
    77: ("Kittler et al. 1998", "Kittler, J., Hatef, M., Duin, R. P. W., Matas, J. (1998). On Combining Classifiers. IEEE TPAMI 20(3), 226–239"),
    78: ("SVTRv2 2025", "Du, Y., Chen, Z., Xie, H., Jia, C., Jiang, Y.-G. (2025). SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition. "
                        "ICCV 2025. arXiv:2411.15858"),
    79: ("pypdfium2 / LiteParse", "pypdfium2（PDFium 的 Python 綁定，PDF 以 150 dpi 渲染）；LlamaIndex LiteParse（`lit parse --format markdown`）"),
    # ---- Phase 13：使用者收集的資料集與文獻（2026-11-28）
    80: ("Karunaratne 2026", "Karunaratne, T. K. M., Ambegoda, T. D. (2026). A Lightweight and Transparent Pipeline for Invoice Information "
                           "Extraction. ADScAI Conference 2026, University of Moratuwa"),
    81: ("Limam et al. 2023", "Limam, M., Dhiaf, M., Kessentini, Y. (2023). Information Extraction from Multi-Layout Invoice Images using FATURA "
                             "Dataset. Research Square preprint, doi:10.21203/rs.3.rs-3711463/v1；資料集 Zenodo 8261508、arXiv:2311.11856（CC BY 4.0）"),
    82: ("Rombach & Fettke 2025", "Rombach, A. M., Fettke, P. (2025). Deep Learning Based Key Information Extraction from Business Documents: "
                                 "Systematic Literature Review. ACM Computing Surveys 58(2), Article 45. doi:10.1145/3749369"),
    83: ("CORD 2019", "Park, S. et al. (2019). CORD: A Consolidated Receipt Dataset for Post-OCR Parsing. NeurIPS 2019 Workshop on Document "
                     "Intelligence（CC BY 4.0）"),
    84: ("SROIE 2019", "Huang, Z. et al. (2019). ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction. ICDAR 2019. arXiv:2103.10213"),
    85: ("WildReceipt / SDMGR 2021", "Sun, H., Kuang, Z., Yue, X., Lin, C., Zhang, W. (2021). Spatial Dual-Modality Graph Reasoning for Key Information "
                                    "Extraction（WildReceipt 隨 MMOCR 釋出）. arXiv:2103.14470"),
    86: ("增值税发票数据集", "百度 AI Studio：增值税发票数据集（zzsfp；PaddleOCR KIE 的 SER / RE 格式：question / answer / linking；未附授權檔）"),
    87: ("invoice-generator", "orsonwang (GitHub). invoice-generator：台灣財政部 B2B A4 格式（格式二）電子發票 PDF 產生器，Go，Apache-2.0"),
    88: ("Gemini 報告 2026-11", "Gemini 研究報告（使用者提供，2026-11）：不依賴 VLM 與 LLM 下使用 PaddleOCR 抽取多格式單據金額之能力邊界與 2025–2026 年研究進展"
                              "（其引用的文獻本研究未逐篇查證）"),
    89: ("財政部 QR Code 規格", "財政部電子發票整合服務平台。電子發票證明聯一維及二維條碼規格說明 1.9 版（民國 111 年 5 月）. "
                             "https://www.einvoice.nat.gov.tw/static/ptl/ein_upload/download/20.pdf"),
    90: ("LayoutLMv3 2022", "Huang, Y., Lv, T., Cui, L., Lu, Y., Wei, F. (2022). LayoutLMv3: Pre-training for Document AI with Unified Text and "
                           "Image Masking. ACM MM 2022. arXiv:2204.08387（官方權重 CC BY-NC-SA 4.0，非商用）"),
    # ---- Phase 14：加速、固定欄位、電子發票 QR（2026-11-28）
    91: ("PaddlePaddle 3.3 安裝表", "PaddlePaddle. Installation Tables（3.3：Windows CUDA 12.9 / cuDNN 9.9 wheel，支援 RTX 50 系列 sm_120）. "
                             "https://www.paddlepaddle.org.cn/documentation/docs/en/install/Tables_en.html"),
    92: ("Gated DeltaNet / FLA", "Yang, S., Kautz, J., Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR 2025. "
                                "arXiv:2412.06464；flash-linear-attention（fla-org，Triton kernel）https://github.com/fla-org/flash-linear-attention"),
    93: ("triton-windows", "woct0rdho. triton-windows：Triton 的 Windows 版（3.9）。https://github.com/woct0rdho/triton-windows"),
    94: ("CUDA Graphs / 靜態 cache", "PyTorch：torch.compile（CUDA Graphs）；Hugging Face transformers 5.x：StaticCache 與生成時自動編譯"
                                  "（cache_implementation=\"static\"、max_cache_len）"),
    # ---- Phase 15：使用者提供的 13 篇文獻（參考資料/20261130）
    95: ("ConRTF 2026", "Thomas, E. et al. (2026). ConRTF: Edge-Constrained Boundary Distribution Refinement for Realtime TransFormer "
                       "Table Structure Recognition. arXiv:2607.00734"),
    96: ("DeepSolo++ 2024", "Ye, M. et al. (2024). DeepSolo++: Let Transformer Decoder with Explicit Points Solo for Multilingual Text "
                           "Spotting. arXiv:2305.19957"),
    97: ("Imbert et al. 2026", "Imbert, F., Corbillé, S., Han, H., Barney Smith, E. H. (2026). Domain Adaptation Based Pipeline for "
                              "Character Classification and Handwritten Text Recognition. arXiv:2611.17952"),
    98: ("Li & Tian 2026", "Li, C., Tian, H. (2026). Enhancing enterprise decision support via swin transformer-based OCR-free information "
                          "extraction. Scientific Reports 16:29214. doi:10.1038/s41598-026-59350-9"),
    99: ("ExTTNet 2024", "Akdoğan, A., Kurt, M. (2024). ExTTNet: A Deep Learning Algorithm for Extracting Table Texts from Invoice "
                        "Images. arXiv:2402.02246"),
    100: ("Yashwant et al. 2025", "Yashwant, S., Dubey, A., Paikray, P., Thulsiram, G. (2025). Invoice Information Extraction: Methods and "
                                 "Performance Evaluation. arXiv:2510.15727"),
    101: ("PILOT 2026", "Hamdi, L., Tamasna, A., Boisson, P., Paquet, T. (2026). PILOT: A Promptable Interleaved Layout-aware OCR. "
                       "arXiv:2504.03621（155M 參數的生成式 OCR）"),
    102: ("DBNet++ 2022", "Liao, M., Zou, Z., Wan, Z., Yao, C., Bai, X. (2022). Real-Time Scene Text Detection with Differentiable "
                        "Binarization and Adaptive Scale Fusion. IEEE TPAMI 45(1)"),
    103: ("Mifsud et al. 2025", "Mifsud, X., Grech, L., Baldacchino, A., Keller, L., Valentino, G., Muscat, A. (2025). Receipt Information "
                              "Extraction with Joint Multi-Modal Transformer and Rule-Based Model. Mach. Learn. Knowl. Extr. 7, 167. "
                              "doi:10.3390/make7040167"),
    104: ("PARSeq 2022", "Bautista, D., Atienza, R. (2022). Scene Text Recognition with Permuted Autoregressive Sequence Models. ECCV 2022；"
                        "https://github.com/baudm/parseq"),
    105: ("Sampaio & Maxcici 2025", "Sampaio, P. R., Maxcici, H. (2025). Unsupervised Document and Template Clustering using Multimodal "
                                   "Embeddings. arXiv:2506.12116"),
    106: ("STNet 2025", "Liu, S., Zhang, Z., Hu, P., Ma, J., Du, J., Wang, Q., Zhang, J., Liu, C. (2025). See then Tell: Enhancing Key "
                       "Information Extraction with Vision Grounding. arXiv:2409.19573（STNet；生成式 KIE ＋ 視覺定位）"),
    # ---- Phase 17（2026-12-02）：demolab deep-research 三個子代理找到、核對過原始來源的文獻
    107: ("Naderi et al. 2024", "Naderi, M. et al. (2024). Towards Interfacing Large Language Models with ASR Systems Using Confidence "
                               "Measures and Prompting. Interspeech 2024. arXiv:2407.21414"),
    108: ("Boros et al. 2024", "Boros, E. et al. (2024). Post-Correction of Historical Text Transcripts with Large Language Models: "
                              "An Exploratory Study. LaTeCH-CLfL 2024（ACL Anthology 2024.latechclfl-1.14）"),
    109: ("Trust or Escalate 2024", "Jung, J., Brahman, F., Choi, Y. (2024). Trust or Escalate: LLM Judges with Provable Guarantees "
                                   "for Human Agreement. arXiv:2407.18370"),
    110: ("Conformal Alignment 2024", "Gui, Y., Jin, Y., Ren, Z. (2024). Conformal Alignment: Knowing When to Trust Foundation Models "
                                     "with Guarantees. arXiv:2405.10301"),
    111: ("PriDe 2023", "Zheng, C. et al. (2023). Large Language Models Are Not Robust Multiple Choice Selectors. arXiv:2309.03882"),
    112: ("Look at the Text 2024", "Wang, X. et al. (2024). Look at the Text: Instruction-Tuned Language Models are More Robust "
                                  "Multiple Choice Selectors than You Think. COLM 2024. arXiv:2404.08382"),
    113: ("ReST 2023", "ICDAR 2023 Competition on Reading the Seal Title（ReST；10,000 張真實印章）. ICDAR 2023. arXiv:2304.11966"),
    114: ("TPP 2023", "Reading Order Matters: Information Extraction from Visually-rich Documents by Token Path Prediction. "
                     "EMNLP 2023. arXiv:2310.11016"),
    115: ("VRDU 2023", "VRDU: A Benchmark for Visually-rich Document Understanding. KDD 2023. arXiv:2211.15421"),
    116: ("SimString 2010", "Okazaki, N., Tsujii, J. (2010). Simple and Efficient Algorithm for Approximate Dictionary Matching. "
                           "COLING 2010（ACL Anthology C10-1096）"),
    117: ("PP-OCRv5 文件 2025", "PaddleOCR 3.x 文件：PP-OCRv5（手寫中文偵測 server 0.803 / mobile 0.744，內部評測集）與印章文字辨識產線"
                              "（PP-OCRv4 印章偵測 Hmean 98.40）. https://github.com/PaddlePaddle/PaddleOCR"),
    # ---- Phase 19（2026-12-04）：參考資料/20261204
    118: ("LayoutXLM 2021", "Xu, Y., Lv, T., Cui, L., Wang, G., Lu, Y., Florencio, D., Zhang, C., Wei, F. (2021). LayoutXLM: Multimodal "
                           "Pre-training for Multilingual Visually-rich Document Understanding. arXiv:2104.08836（權重 CC BY-NC-SA 4.0，非商用）"),
    119: ("LiLT 2022", "Wang, J., Jin, L., Ding, K. (2022). LiLT: A Simple yet Effective Language-Independent Layout Transformer for "
                      "Structured Document Understanding. ACL 2022. arXiv:2202.13669；https://github.com/jpWang/LiLT（MIT）"),
    120: ("Qianfan-OCR 2026", "Baidu Qianfan Team (2026). Qianfan-OCR: A Unified End-to-End Model for Document Intelligence. "
                             "arXiv:2603.13398；https://github.com/baidubce/Qianfan-VL"),
    121: ("XFUND 2021", "XFUND：多語表單理解基準（中、日、西、法、義、德、葡 7 種語言，每種 149 份訓練 / 50 份測試；SER ＋ RE 的 key–value 標註），"
                       "隨 LayoutXLM 發表（Xu et al., 2021, arXiv:2104.08836；https://aka.ms/layoutxlm）；CC BY-NC-SA 4.0"),
    # ---- Phase 20（2026-12-05 ～ 12-09）：參考資料/20261209 ＋ LiLT 實驗
    122: ("許翔逸 2026（碩論）", "許翔逸（指導教授：林世崧）(2026-06). 自然場景下繁體中文營養標示之強健性 OCR 後處理演算法研究. "
                            "中國文化大學資訊工程學系碩士論文（動態中心點行聚類 T = α·H̄、X 排序、同義詞字典、單位退避）"),
    123: ("XLM-R 2020", "Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL 2020. arXiv:1911.02116"
                       "（XLM-RoBERTa base，MIT；LiLT 的文字流用 nielsr/lilt-xlm-roberta-base，commit 3932559）"),
    # ---- Phase 30R（2026-12-18 ～ 12-19）：參考資料/20261218 的 Phase 30 指南
    124: ("GeoLayoutLM 2023", "Luo, C., Cheng, C., Zheng, Q., Yao, C. (2023). GeoLayoutLM: Geometric Pre-training for Visual Information "
                             "Extraction. CVPR 2023. arXiv:2304.10759；AlibabaResearch/AdvancedLiterateMachinery（commit fb6187eb，Apache-2.0）"),
    125: ("BROS 2022", "Hong, T., Kim, D., Ji, M., Hwang, W., Nam, D., Park, S. (2022). BROS: A Pre-trained Language Model Focusing on Text "
                      "and Layout for Better Key Information Extraction from Documents. AAAI 2022. arXiv:2108.04539"),
    # ---- Phase 32（2026-12-19）
    126: ("PaddleOCR-VL-1.8 2026", "PaddlePaddle（2026）. PaddleOCR-VL-1.8 技術報告. arXiv:2612.04209；PaddleOCR 3.8.0 release（2026-12-03）；"
                                  "Hugging Face PaddlePaddle/PaddleOCR-VL-1.8（0.96 B、Apache-2.0）"),
    # ---- Phase 33（2026-12-23 起）
    127: ("EuroBERT 2025", "Boizard, N., Gisserot-Boukhlef, H., Guerreiro, D. M., et al. (2025). EuroBERT: Scaling Multilingual Encoders for "
                          "European Languages. arXiv:2503.05500（210M / 610M / 2.1B，15 種語言，遮字訓練的雙向編碼器；Apache-2.0）"),
    128: ("SVTRv2 2025", "Du, Y., Chen, Z., Xie, H., Jia, C., Jiang, Y.-G. (2025). SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text "
                        "Recognition. ICCV 2025. arXiv:2411.15858；https://github.com/Topdu/OpenOCR（OpenOCRv2 辨識模型，Apache-2.0）"),
    129: ("LLM2Vec 2024", "BehnamGhader, P. et al. (2024). LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders. COLM 2024. "
                         "arXiv:2404.05961（把只看左邊的注意力改成雙向 → 語言模型當編碼器）"),
    130: ("Model soups 2022", "Wortsman, M. et al. (2022). Model soups: averaging weights of multiple fine-tuned models improves accuracy "
                             "without increasing inference time. ICML 2022. arXiv:2203.05482"),
    131: ("WiSE-FT 2022", "Wortsman, M. et al. (2022). Robust fine-tuning of zero-shot models. CVPR 2022. arXiv:2109.01903"
                         "（原權重與微調權重的加權平均）"),
    132: ("KVP10k 2024", "Naparstek, O. et al. (2024). KVP10k: A Comprehensive Dataset for Key-Value Pair Extraction in Business Documents. "
                        "ICDAR 2024. arXiv:2405.00505"),
    133: ("DocVQA 2021", "Mathew, M., Karatzas, D., Jawahar, C. V. (2021). DocVQA: A Dataset for VQA on Document Images. WACV 2021. "
                         "arXiv:2007.00398（真人答對 94.36%，ANLS 0.981）"),
    134: ("Kleister 2021", "Stanisławek, T., Graliński, F., Wróblewska, A., et al. (2021). Kleister: Key Information Extraction Datasets Involving "
                           "Long Documents with Complex Layouts. ICDAR 2021. arXiv:2105.05796（兩個標註者一致 97.86% / 97.45%）"),
    135: ("FUNSD 修訂 2020", "Vu, H. M., Nguyen, D. T.-N. (2020). Revising FUNSD dataset for key-value detection in document images. arXiv:2010.05322"),
    136: ("PEneo 2024", "Lin, Z., Wang, J., Li, T., et al. (2024). PEneo: Unifying Line Extraction, Line Grouping, and Entity Linking for End-to-end "
                        "Document Pair Extraction. ACM MM 2024. arXiv:2401.03472（RFUND：FUNSD 與 XFUND 的重標版）"),
    137: ("Garza 2023", "Garza, M. Y. et al. (2023). Error Rates of Data Processing Methods in Clinical Research: A Systematic Review and Meta-Analysis. "
                        "Research Square 預印本，doi:10.21203/rs.3.rs-2386986/v2（病歷摘錄每欄錯 6.57%）"),
    138: ("mmBERT 2025", "Marone, M., Weller, O., Fleshman, W., Yang, E., Lawrie, D., Van Durme, B. (2025). mmBERT: A Modern Multilingual Encoder with "
                         "Annealed Language Learning. arXiv:2509.06888（1,800 多種語言，遮字訓練的雙向編碼器；MIT）"),
    139: ("LoRA 2022", "Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685"
                       "（只訓練加在每一層上的小矩陣）"),
    140: ("FinePDFs 2025", "Hugging Face（2025）. FinePDFs 資料集（HuggingFaceFW/finepdfs，ODC-By 1.0）；第三輪單據的網址清單，原檔取自 Common Crawl"),
}
