<div align="center">

  <img src="assets/logo.png" alt="TRACER owl logo" width="130">

  <h2>TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection</h2>

  <p>
    <a href="https://github.com/LangShiyun">Shiyun Lang</a> &nbsp;·&nbsp;
    <a href="https://github.com/guanhaisu">Haisu Guan</a> &nbsp;·&nbsp;
    <a href="https://www.yuliang-liu.com/">Yuliang Liu</a>
  </p>
  <p>Huazhong University of Science and Technology</p>

  <a href="https://arxiv.org/abs/2612.18922"><img src="https://img.shields.io/badge/Arxiv-Paper-b31b1b.svg?logo=arXiv" alt="arXiv Paper" title="arXiv:2612.18922"></a>
  <a href="https://huggingface.co/LangShiyun/tracer-5b"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Huggingface-Model-yellow.svg" alt="Hugging Face Model" title="Model download link coming soon"></a>
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Huggingface-Dataset-yellow.svg" alt="Hugging Face Dataset" title="Training data planned for release after paper acceptance">
  <a href="https://langshiyun.github.io/TRACER/"><img src="https://img.shields.io/badge/%F0%9F%8C%8E%20Project_Page-TRACER-blue.svg" alt="TRACER Project Page"></a>
  <br>
  <a href="https://mp.weixin.qq.com/s/SZeGGIVk07h-g2j45q25eg"><img src="https://img.shields.io/badge/WeChat%4052CV-000000.svg?logo=wechat&amp;logoColor=07C160" alt="WeChat@52CV" title="我爱计算机视觉 · TRACER 论文解读"></a>

</div>

---

## 📢 News

- **[2026.12.14]** 🔥 We have released **TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection**, including the inference code and model weights. Check out the [paper](https://arxiv.org/abs/2612.18922). **Training data and training code are coming soon.**

<a id="overview"></a>

## 🔎 Overview

Recent advances in image generation and editing have led to increasingly diverse and realistic image forgeries, making reliable detection more challenging.
However, existing forensic methods are typically designed for specific forgery forms and rely on type-specific artifacts, such as boundary and noise inconsistencies in locally manipulated images or structural and frequency irregularities in AI-generated images, making them difficult to extend to other forgery scenarios.
To address this limitation, we propose **TRACER**, a generalizable image forgery detection framework for diverse forgery forms.
Our key insight is that forgery processes introduce anomalous deviations from real-image distributions, which we aim to capture jointly from fine-grained and logical views.

<p align="center">
  <img src="assets/overview.png" alt="TRACER overview" width="90%">
</p>

Accordingly, TRACER adopts a dual-stream architecture that models each evidence view with a dedicated stream.
To promote their collaboration, **Bidirectional Evidence Sharing** facilitates information exchange between streams, while **Hybrid Layer Interaction** controls where such exchange occurs across feature depths.
**Progressive Evidence Training** then gradually activates cross-stream interaction.

<p align="center">
  <img src="assets/framework.png" alt="TRACER dual-stream architecture and progressive evidence training" width="90%">
</p>

Across benchmarks covering several forgery scenarios, TRACER achieves state-of-the-art performance, improving average evidence localization mIoU by 8.5% and judgment accuracy by 21.7%.
It also reaches 93.6% zero-shot accuracy on synthetic images and videos from recent generators.
These results show the potential of dual evidence modeling for accurate and generalizable image forgery detection.

<a id="installation"></a>

## 🛠️ Installation

Please clone our repository and change to that folder.

```bash
git clone https://github.com/LangShiyun/TRACER.git
cd TRACER
```

Please follow the steps below to configure the environment.

```bash
conda create -n tracer python=3.10 -y
conda activate tracer

pip install -r requirements.txt
```

<a id="quick-start"></a>

## 🚀 Quick Start

### Download TRACER weights

You can download the TRACER weights from [here](https://huggingface.co/LangShiyun/tracer-5b).

### Inference

You can quickly start inference by running the following command:

```bash
bash inference.sh
```

The results should be like:

<table>
  <tr>
    <td align="center" valign="top" width="16%"><strong>Copy-Move</strong><br><img src="assets/Flyers_on_a_table_Copy-move.jpg" alt="" width="0" height="140" align="middle"><img src="assets/Flyers_on_a_table_Copy-move.jpg" alt="Input image" width="140" align="middle"></td>
    <td align="center" valign="top" width="16%"><strong>Mask</strong><br><img src="assets/Flyers_on_a_table_Copy-move_mask.png" alt="" width="0" height="140" align="middle"><img src="assets/Flyers_on_a_table_Copy-move_mask.png" alt="Predicted binary mask" width="140" align="middle"></td>
    <td align="center" valign="top" width="16%"><strong>Deepfake</strong><br><img src="assets/A_group_photo.jpg" alt="" width="0" height="140" align="middle"><img src="assets/A_group_photo.jpg" alt="Input image" width="140" align="middle"></td>
    <td align="center" valign="top" width="16%"><strong>Mask</strong><br><img src="assets/A_group_photo_mask.png" alt="" width="0" height="140" align="middle"><img src="assets/A_group_photo_mask.png" alt="Predicted binary mask" width="140" align="middle"></td>
    <td align="center" valign="top" width="16%"><strong>AI-generation</strong><br><img src="assets/A_green_convertible.png" alt="" width="0" height="140" align="middle"><img src="assets/A_green_convertible.png" alt="Input image" width="140" align="middle"></td>
    <td align="center" valign="top" width="16%"><strong>Mask</strong><br><img src="assets/A_green_convertible_mask.png" alt="" width="0" height="140" align="middle"><img src="assets/A_green_convertible_mask.png" alt="Predicted binary mask" width="140" align="middle"></td>
  </tr>
  <tr>
    <td colspan="2" valign="top">
      <b>Diagnosis:</b> forgery<br><br>
      The right-hand Perth flyer appears to be a pasted copy of the left one, with softer edges and an inconsistent shadow...
    </td>
    <td colspan="2" valign="top">
      <b>Diagnosis:</b> forgery<br><br>
      The woman's face on the right shows overly smooth skin, inconsistent lighting, and blending artifacts along the jawline and hairline...
    </td>
    <td colspan="2" valign="top">
      <b>Diagnosis:</b> forgery<br><br>
      The license plate characters appear malformed and illegible, with inconsistent lighting and reflections on the car's bodywork...
    </td>
  </tr>
</table>

### Training

The training code and data will be released after our paper is accepted.


## 📖 Citation

If you find TRACER useful in your research, please cite our paper as follows:

```bibtex
@article{lang2026tracer,
  title={{TRACER}: Dual Evidence Modeling for Generalizable Image Forgery Detection},
  author={Lang, Shiyun and Guan, Haisu and Liu, Yuliang},
  journal={arXiv preprint arXiv:2612.18922},
  year={2026},
  url={https://arxiv.org/abs/2612.18922}
}
```



## 🙏 Acknowledgements

TRACER builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Segment Anything](https://github.com/facebookresearch/segment-anything), and the [ms-swift](https://github.com/modelscope/ms-swift) training framework. We thank their authors and the dataset contributors for making this research possible.

For questions, contact [shiyunlang@hust.edu.cn](mailto:shiyunlang@hust.edu.cn).
