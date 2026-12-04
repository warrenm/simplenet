# Recognizing Handwritten Digits with SimpleNet in MPSGraph

## Abstract

We replicate Hasanpour et al (2016)'s results on recognizing handwritten digits with the SimpleNet CNN architecture, implemented for Apple GPUs via the Metal Performance Shaders Graph API. Training and inference are demonstrated with applications written in the Swift programming language. Key results are reproduced and real-time inference is demonstrated.

## Introduction

Recognizing handwritten digits with computers is well-trod territory, spanning back to at least 1960. Many machine learning techniques—from K-nearest-neighbors and support vector machines to various depths of neural networks—have achieved increasing degrees of accuracy over the years. Convolutional neural networks, even of modest size, proved especially capable of high accuracy starting in the late 1980s. In this project, I set out to replicate the results of Hasanpour et al (2016) ([arXiv](https://arxiv.org/pdf/1608.06037), [GitHub](https://github.com/Coderx7/SimpleNet_Pytorch)) by implementing the SimpleNet[^1] architecture in Apple's [Metal Performance Shaders Graph](https://developer.apple.com/documentation/metalperformanceshadersgraph) (MPSGraph) API. SimpleNet is a modular convolutional neural network (CNN) architecture that is capable of scaling to various machine learning and computer vision tasks. Here, the goal was to match a "slimmed-down" version of SimpleNet's then-state-of-the-art accuracy rate on handwritten digit recognition, using LeCun et al's [MNIST dataset](https://web.archive.org/web/20200430193701/http://yann.lecun.com/exdb/mnist/).

[^1]: Not to be confused with Liu, et al's later 2023 work of the same name.

## SimpleNet Architecture

The basic building block of the SimpleNet architecture is a convolutional layer with a learned 3×3 kernel. In our implementation, these blocks are chained together to form a 13 convolutional layer network followed by a linear classifier. Batch normalization is applied after most layers to increase training speed and stability (the corresponding scales ($\gamma$) and offsets ($\beta$) of each layer are thus also learned parameters). The activation function is the familiar ReLU. Max-pooling (2×2) is applied after layers 4, 7, 9, 12, and 13 to downsample the feature maps while retaining local maxima. We did not use dropout in our implementation.

![Block diagram of our SimpleNet implementation showing all convolutional layers, input normalization, and classification operations.](Figures/architecture.png)

## Implementing SimpleNet with MPSGraph

Machine learning programs in MPSGraph are implemented as graphs of primitive operations that consume and produce tensors of compatible shape. In the GPU backend of MPSGraph, these graphs are lowered to GPU programs consisting of one or more fused kernels. The primary implementation activities are thus describing the SimpleNet network in terms of MPSGraph primitives, shaping the input appropriately, and applying classification at the end to produce a useful output.

### Input Tensors

We use NHWC convention throughout for input tensor shapes. The MNIST dataset consists of single-channel (grayscale) 28×28 pixel images. For training, we follow the example of Hasanpour and use batches of 100 images, leading to an input shape of [100, 28, 28, 1]. These are imported via a lightweight IDX file parser into the `MPSGraphTensorData` instance that acts as the input for each training update.

During inference, we only evaluate a single image instance, so the input tensor has shape [1, 28, 28, 1].

In every case, input values are converted from 8-bit grayscale to single-precision floating point (FP32), standardized using the training-set mean and standard deviation (see figure above for formula).

### Classification

The final feature maps are reshaped to [batch size, 64]. A learned linear classifier maps these features to ten logits per image. The classifier weights and biases are additional learned parameters.

### Training

During training, our loss function is the [softmax cross-entropy with mean reduction](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph/softmaxcrossentropy(_:labels:axis:reuctiontype:name:)) over the one-hot labels of the input images. The gradient of each learned parameter is treated as an "updatable" which carries a history tensor. We optimize the parameters using SGD with [Nesterov momentum]((https://apxml.com/courses/deep-learning-regularization-optimization/chapter-5-foundational-optimizers/nesterov-accelerated-gradient)), maintaining a history tensor for each parameter.

The heart of each convolutional layer is a [2D convolution operation](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph/convolution2d(_:weights:descriptor:name:)). Convolutions use 3×3 kernels except for layers 11 and 12, which use 1×1 kernels. Weights use fan-in-scaled uniform initialization, except in convolutional layers 3–5, which use a zero-mean Gaussian with standard deviation 0.01.

Since MNIST has 60,000 training images, our batch size of 100 results in 600 updates per epoch. Each training step evaluates the loss and its gradients, computes updated parameters and momentum histories, then commits those values. The training program implements resumable checkpointing so that training runs can be interrupted and/or moved between machines.

### Inference

The inference net is identical to the training network, with the omission of Nesterov bookkeeping. In this case, we simply take the [softmax](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph/softmax(with:axis:name:)) over the logits to get digit probabilities. The output shape is [_n_, 10], where n=1 for the single input image supported by the demo. This is what drives the digit likelihood visualization in the demo application.

### Minutiae

We have omitted numerous implementation details here for the sake of brevity. 

For example, training uses per-channel batch statistics and maintains exponentially weighted running statistics with decay factor 0.95. Inference uses the saved running statistics.

Additionally, the learning rate of the network is adjusted across epochs as specified in Hasanpour. The first 32,000 updates are performed with learning rate 1e-2, falling to 1e-6 after update 74,000. Consult the implementation for details.

## Results

We replicated Hasanpour's 2016 results on MNIST, achieving an accuracy of 99.64% on the test set after the prescribed 390 training epochs. Inference runs in 12–20ms on Apple M2 Max, making it suitable for real-time digit recognition.

### Caveats

SimpleNet is not as "simple" as other networks that achieve similar results on MNIST, such as [LeNet 5](http://yann.lecun.com/exdb/lenet/). This is mostly because SimpleNet is a more capable and general network: in its full form it compares favorably to larger networks on measures such as CIFAR-10, CIFAR-100, and ImageNet-top1. Nevertheless, the slimmed model as implemented here weighs only 1.3MB at single-precision, more than small enough for mobile and even embedded applications.

### Future Directions

As implemented, the network does not exploit dedicated inference hardware in Apple Silicon processors (i.e., the Apple [Neural Engine](https://en.wikipedia.org/wiki/Neural_Engine), or ANE). ANE prefers lower-precision tensors for faster inference. We anticipate that our implementation could be scaled down to FP16 or lower precision without troublesome loss of accuracy, though we have not performed these experiments yet.

## Demo

The demo application is written in Swift and primarily uses AppKit and SceneKit for UI. It allows the user to draw their own digit, or load an example digit sourced from the MNIST training set. It visualizes the set of post-ReLU activations for the selected layer and the inferred probabilities for each digit.

![Screenshot of the inference demo application](Figures/demo.png)

## Training the model from scratch

The project includes a command-line program, `train`, which can be used to perform the training procedure from scratch. Once the MNIST dataset is available locally, the following two invocations reproduce the results reported here. Training takes 2–3 hours on the author's M2 Max.

```bash
train --step-count 234000 \
      --training-images train-images.idx3-ubyte \
      --training-labels train-labels.idx1-ubyte \
      --test-images t10k-images.idx3-ubyte \
      --test-labels t10k-labels.idx1-ubyte
train --export simplenet-slim-mnist-fp32-checkpoint.safetensors \
      --output simplenet-slim-mnist.safetensors
```

The MNIST dataset is not included in this repository. You can retrieve it from [the Internet Archive here](https://web.archive.org/web/20200430193701/http://yann.lecun.com/exdb/mnist/) or another trusted source. Gzipped files should be extracted before training. The filenames above are representative and may be adapted to MNIST or similarly shaped training and test datasets.

#### AI Usage Disclosure
I used Codex (GPT-6.1 Sol) extensively during this project. In particular, I had it coach me in how to adapt SimpleNet's open-source PyTorch implementation to MPSGraph. We also iterated on user interface design for the demo application. I wrote 95% of the code in this project by hand, making reference to Codex output, Google AI summaries, and other online resources such as Stack Overflow. I wrote this project report by myself with technical and prose style suggestions from Codex. Figure 1 was generated by Codex and tweaked by hand.