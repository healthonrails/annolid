# Third-Party Notices for DreamLite2 Runtime

This subpackage integrates and adapts the inference runtime for
[ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2)
([github.com/bytedance/DreamLite2](https://github.com/bytedance/DreamLite2)).

## Code Licenses

- **DreamLite2 model & pipeline code** (`compat.py`, `rope.py`, `taef2.py`,
  `transformer.py`, `pipeline_common.py`, `pipeline.py`):
  Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
  Licensed under the **Apache License, Version 2.0**.
- **TAESD autoencoder implementation** (`taesd.py`):
  Copyright (c) 2023 Ollin Boer Bohan; Modifications Copyright (c) 2026 ByteDance Ltd.
  Licensed under the **MIT License** (`https://github.com/madebyollin/taesd`).

## Model Weights License

Pretrained model weights downloaded on demand from Hugging Face
(`ByteDance/DreamLite2`, including `DreamLite2-base` and `DreamLite2-mobile`)
are distributed separately under **CC BY-NC 4.0** (non-commercial use only).
No model weights are bundled in the Annolid repository.
