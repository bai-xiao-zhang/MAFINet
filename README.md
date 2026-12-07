# MAFINet: A Multimodal Adaptive Feature Fusion Interaction Network for Hybrid EEG-fNIRS Decoding

This repository provides the official implementation of **MAFINet**: A Multimodal Adaptive Feature Fusion Interaction Network for Hybrid EEG-fNIRS Decoding.

Unlike conventional static fusion strategies, MAFINet introduces an adaptive learning paradigm consisting of the following key components:

1) **Dual-pooling synergistic multi-scale convolution (DPSM-CNN) module**: Introduces synergistic dual-pooling attention to modulate spatial dependencies of EEG frequency bands and fNIRS components inputs. This design strengthens the complementarity between local and global features and enhances the model's capability to capture complex multi-scale temporal dynamics through parallel standard and dilated convolutions.
2) **Attention-guided cross-feature fusion (ACFF) module**: Adaptively weights each feature branch by utilizing multi-head self-attention and a dynamic independent weight allocation mechanism. This mitigates modality dominance and feature suppression effects during the early fusion process, ensuring that complementary multi-source information is efficiently and equitably integrated.
3) **Adaptive deep supervision strategy**: Mitigates optimization imbalances across heterogeneous feature hierarchies by assigning bounded, learnable weights to the seven auxiliary classification losses. The main classification loss retains a fixed weight of 1, while the auxiliary weights adapt during training.

---

## Requirements

- Python 3.9 – 3.11  
- PyTorch 2.3.1  
- NumPy 1.26.4  
- Pandas 2.2.2
- Matplotlib  3.10.6 
- tqdm 4.64.1  
- openpyxl  3.1.5
- torch 2.3.1+cu121
- scikit-learn       1.7.2
- scipy              1.16.2
- Bottleneck 1.4.2
- numexpr 2.11.0
- mkl_fft 2.1.1
- mkl_random 1.3.0
- seaborn 0.13.2

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

1. **Prepare data** in `.npz` format with keys: `eeg`, `hbo`, `hbr`, `label`, `eeg_fs`, `fnirs_fs`.  
2. **Run training and evaluation**:

The script includes K-Fold cross-validation, early stopping, adaptive LR scheduling, and metrics (Accuracy, Macro-F1, Cohen’s Kappa). Best models are saved automatically.

---

## Dataset & Data Availability

The datasets used in this study are publicly available from TU Berlin. You can access the data via the following official portals:

- **Simultaneous EEG-NIRS Dataset**: [https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/](https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/)
- **Hybrid BCI (hBCI) Dataset**: [https://doc.ml.tu-berlin.de/hBCI/](https://doc.ml.tu-berlin.de/hBCI/)

Source code for our proposed MAFINet model and analysis is publicly available at: [https://github.com/xiaobai/MAFINet](https://github.com/xiaobai/MAFINet)

---

## Citation & Acknowledgement

This work and code are inspired by foundational open-source implementations in the hybrid BCI community and the preprocessing methods described therein. We sincerely thank the researchers for making their work publicly available.

- **Open Access TU Berlin Datasets**:  
	Shin, J., von Lühmann, A., Blankertz, B., Kim, D.W., Jeong, J., Hwang, H.J., & Müller, K.R. (2016).  
	*Open access dataset for EEG+NIRS single-trial classification*. IEEE Transactions on Neural Systems and Rehabilitation Engineering, 25, 1735–1745.  
	doi: [10.1109/TNSRE.2016.2628057](https://doi.org/10.1109/TNSRE.2016.2628057)
