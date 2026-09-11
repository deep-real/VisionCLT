# [ECCV'26 Oral] World Knowledge” in the Weights: Reading Concept Circuits of Vision Transformers

[[Paper](https://arxiv.org/pdf/2609.09055)] [[Video](https://www.youtube.com/watch?v=EbJooSGQbtY)] [[DeepREAL Lab](https://deep-real.github.io/)]

This repository holds the Pytorch implementation of [Inside the Visual Mind: Neuroscience-Motivated Concept Circuits for Interpreting and Steering Vision Transformers](https://arxiv.org/pdf/2609.09055) by [Yanlin Chen](https://yanlinchen.org), [Tang Li](https://tangli0305.github.io/) and [Xi Peng](https://deep-real.github.io/dr_xipeng.html).
If you find our paper and code useful in your research, please consider citing:

```
@inproceedings{chen2026world,
 title={"World Knowledge" in the Weights: Reading Concept Circuits of Vision Transformers},
 author={Chen, Yanlin and Li, Tang and Peng, Xi},
 booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
 year={2026}
}
```

## Overview
To understand the inner workings of Vision Transformers (ViTs), we adopt Cross-Layer Transcoders (CLTs) to read concept circuits of ViTs. It enables a wide range of applications, such as discovering spurious correlations, removing spurious correlations and comparing ViTs trained from different supervision paradigms.

![method](images/overview.png)

## Installation
Run `pip install .` in `SAElens` and `circuit-tracer`, respectively.

## Train CLTs
To train a CLT for CLIP-B/32 on ImageNet with default hyper-parameters, first set `/path/to/your/ImageNet/root` in `train_clt.py`, then directly run
```
python train_clt.py
````
You can also change the model by changing `model_name` to corresponding huggingface id.

## Interpret Features
See `visualize_features.ipynb`

## Read Concept Circuits
See `global_concept_circuit.ipynb` and `instance_concept_circuit.ipynb`.


## Acknowledgement
Part of our code is borrowed from the following repositories.

- [circuit-tracer](https://github.com/decoderesearch/circuit-tracer)
- [SAELens](https://github.com/decoderesearch/SAELens)

We thank to the authors for releasing their codes. Please also consider citing their works.