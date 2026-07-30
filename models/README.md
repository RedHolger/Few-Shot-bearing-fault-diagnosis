# Model Card: Prototypical Network — Bearing Fault Diagnosis

## Model Description
Conv1D-based Prototypical Network for few-shot bearing fault classification.

## Architecture
- 4-layer Conv1D encoder (64→128→128→256 channels)
- Global average pooling + FC to 256-dim embedding
- Euclidean distance to class prototypes

## Dataset
CWRU Bearing Dataset (12kHz, 4 fault types, 4 severity levels)

## Training
- 5-way, 5-shot episodic training
- 500 episodes/epoch, 100 epochs
- Adam lr=0.001, StepLR decay

## Performance
| Setting | Accuracy |
|---------|----------|
| 5-way 1-shot | ~87% |
| 5-way 5-shot | ~94% |
| Unseen fault | ~75% |

## Size
1.8M parameters, 7.2 MB (FP32)

## Hardware
CPU inference: ~8ms per sample

## Limitations
- Requires support set at inference time
- Unseen fault detection via confidence thresholding only