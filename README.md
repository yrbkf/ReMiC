# ReMiC: Representation-Driven Token Pruning for 3D VLMs via Minimax Hierarchical Clustering

[![arXiv: 2611.28124](https://img.shields.io/badge/arXiv-2611.28124-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.28124) [![Code: GitHub](https://img.shields.io/badge/Code-GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/yrbkf/ReMiC)

ReMiC is a training-free visual token pruning method for 3D VLMs that selects representative tokens from multi-view observations to reduce inference costs. This repository provides the official implementation of ReMiC for [Video-3D LLM](https://github.com/LaVi-Lab/Video-3D-LLM).

We evaluate ReMiC on three 3D VLMs across five scene understanding benchmarks. On Video-3D LLM, ReMiC retains **93.19% of the original performance** with only **10% of the visual tokens**, while achieving a **2.04× end-to-end inference speedup** on a single NVIDIA RTX 3090.

## Installation

Clone ReMiC and Video-3D LLM into the same parent directory:

```bash
git clone https://github.com/yrbkf/ReMiC.git
git clone https://github.com/LaVi-Lab/Video-3D-LLM.git
cd Video-3D-LLM
```

Follow the [Video-3D LLM installation instructions](https://github.com/LaVi-Lab/Video-3D-LLM#installation) to set up the environment. ReMiC uses PyTorch, Triton, and NumPy.

Copy the ReMiC implementation into the Video-3D LLM codebase:

```bash
cp -R ../ReMiC/llava/. llava/
```

All subsequent commands should be run from the Video-3D LLM root directory.

## Model and Data

- **Model:** Download the [Video3D-LLM-LLaVA-Qwen-Uniform-32](https://huggingface.co/zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32) checkpoint and place it under `ckpt/Video3D-LLM-LLaVA-Qwen-Uniform-32/`.
- **Data:** Follow the [data preparation instructions](https://github.com/LaVi-Lab/Video-3D-LLM/blob/main/scripts/3d/preprocessing/README.md) of Video-3D LLM. The processed data are available on [Hugging Face](https://huggingface.co/datasets/zd11024/Video-3D-LLM_data).

No additional model weights are required for ReMiC.

## Evaluation

### ScanQA

Run inference with 32 uniformly sampled views and a 10% visual token retention ratio:

```bash
CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_scanqa \
  --model-path ckpt/Video3D-LLM-LLaVA-Qwen-Uniform-32 \
  --question-file data/processed/scanqa_val_llava_style.json \
  --answer-file result/scanqa/remic_10.jsonl \
  --video-folder data --embodiedscan-folder data/embodiedscan \
  --frame_sampling_strategy uniform --max_frame_num 32 \
  --n_gpu 1 --overwrite_cfg true --temperature 0 \
  --remic-keep-ratio 0.10
```

The visual token retention ratio can be adjusted via `--remic-keep-ratio`. Use a new answer filename for each run.

Evaluate the predictions using the original ScanQA evaluation script:

```bash
python -m llava.eval.eval_scanqa \
  --input-file result/scanqa/remic_10.jsonl
```

### Quick Test

To run inference on a single question, extract the first sample using `jq`:

```bash
jq '.[:1]' data/processed/scanqa_val_llava_style.json > scanqa_one.json
```

Run the inference command above with `--question-file scanqa_one.json` and `--answer-file result/scanqa/one.jsonl`.

## Acknowledgements

Our implementation builds upon [Video-3D LLM](https://github.com/LaVi-Lab/Video-3D-LLM). We thank the authors for their excellent work.

## License

The ReMiC code is licensed under the [Apache License 2.0](LICENSE).

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{yan2026remic,
  title={ReMiC: Representation-Driven Token Pruning for 3D VLMs via Minimax Hierarchical Clustering},
  author={Yan, Bangfeng and Zhang, Chaoning and Liu, Yuanhao and Zheng, Pengcheng and Li, Mengyuan and Dong, Wei and Zheng, Sheng and Yang, Yang},
  journal={arXiv preprint arXiv:2611.28124},
  year={2026}
}
```
