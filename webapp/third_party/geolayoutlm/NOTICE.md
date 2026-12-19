# GeoLayoutLM（第三方原始碼，未修改）

- 來源：https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/fb6187ebe5374d5682ac0bc05f31e3639ab6fb15/DocumentUnderstanding/GeoLayoutLM
- 授權：Apache License 2.0（見 LICENSE.md）。Copyright (c) Alibaba, Inc. and its affiliates.
- 這裡只放推論需要的檔案，內容與上游 commit fb6187eb **逐字相同**（沒有修改）：
  `bros/{configuration_bros, modeling_bros, modeling_bros_convnext, tokenization_bros, transformer_local, vision_model, convnext}.py`、
  `model/geolayoutlm_vie.py`、`configs/GeoLayoutLM_large_model_config.json`。
- transformers 5 的相容層在 `webapp/kv_neural.py`（執行時補上 v4 的函式，不改這些檔案）。
- 用途：`webapp/kv_neural.py` 的 B2 模型（Phase 30R 在 XFUND-zh 上微調的 GeoLayoutLM-large；權重另外放在模型資料夾）。
