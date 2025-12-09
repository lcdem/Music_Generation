# CMT_CPBP - Chord Conditioned Melody Transformer with Constraint Programming

## Project Structure

```
CMT_CPBP/
├── run.py                 # Main training and sampling script
├── model.py               # CMT architecture (ChordConditionedMelodyTransformer)
├── trainer.py             # Training class (CMTtrainer)
├── dataset.py             # Data loading and preparation
├── preprocess.py          # MIDI file preprocessing
├── cp.py                  # MiniCPBP integration (Constraint Programming)
├── preparing_constraints.py  # CP constraint preparation based on pattern analysis
├── chords_operations.py   # Chord operations
├── cmt_methods.py         # CMT utility methods
├── layers.py              # Model layers (attention, embeddings)
├── loss.py                # Loss functions (FocalLoss)
├── hparams-sampling.yaml  # Sampling configuration
├── minicpbp/              # MiniCPBP library (Java CP solver)
└── utils/                 # Utility modules
    ├── hparams.py         # Hyperparameter management
    ├── logger.py          # Logging utilities
    ├── metrics.py         # Evaluation metrics
    ├── tf_logger.py       # TensorBoard logging
    └── utils.py           # General utilities
```

## Prerequisites

### Python Environment

The project uses **Python 3.10** with the following key dependencies:

- **PyTorch (with CUDA support)
- **NumPy**
- **SciPy**
- **pretty-midi**
- **tqdm**
- **dill**
- **jep** (Java-Python integration)
- **PyYAML**
- **tensorboard** and **tensorboardx**
- **matplotlib**
- **librosa**

### System Dependencies

- **Java 21+**: Required for MiniCPBP
- **Maven 3.9+** : For building MiniCPBP

### Installation

1. Install Python dependencies:
```bash
pip install torch numpy scipy pretty-midi tqdm dill jep pyyaml tensorboard tensorboardx matplotlib librosa
```

2. Install Java 21 (Zulu JDK):
   - Download from: https://www.azul.com/downloads/
   - Configure the path in `cp.py` if necessary

3. Install Maven:
   - Or download from: https://maven.apache.org/download.cgi

4. Compile MiniCPBP:
```bash
cd minicpbp
mvn clean package
```

## Training the CMT

To train your own CMT model, please read the original CMT documentation: https://github.com/ckycky3/CMT-pytorch

## Sample Generation

### With CMT only

```bash
python run.py --idx 0 --sample --restore_epoch 100
```

### With CPBP

1. Enable CP in `hparams-sampling.yaml`:
```yaml
model:
  cp:
    activate: true
    minicpbp_path: ./minicpbp
    # ... other CP parameters
```

2. Generate samples:
```bash
python run.py --idx 0 --sample --restore_epoch 100
```

### Command Line Options

- `--idx` : Experiment number (default: 0)
- `--gpu_index` : GPU index to use (default: 0)
- `--ngpu` : Number of GPUs (0 = CPU, default: 1)
- `--optim_name` : Optimizer ('adam', 'sgd', 'rmsprop', default: 'adam')
- `--restore_epoch` : Epoch to restore (-1 to start from scratch, default: -1)
- `--load_rhythm` : Load a pre-trained rhythm model
- `--seed` : Random seed (default: 1)
- `--sample` : Sampling mode (instead of training)


## Data and artifacts

Datasets, preprocessed artifacts (`*.pkl`), and model checkpoints are **not included** in this repository.  
This module is intended to showcase the core model and MiniCPBP integration.

