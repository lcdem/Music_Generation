# Music Generation with Long-Term Structure Using Constraint Programming and Transformer-Based Decoders
This repository contains research code from my Master's project on **music generation with long-term structure**, combining a Transformer-based decoder (CMT) with constraint programming (MiniCPBP).

- **CMT_CPBP/** module - generative model + constraint solver. 
- Pattern_Detection - pattern mining + analysis (to be added later).

It accompanies my work accepted at the Composite AI Workshop, IJCAI 2025: ["Music Generation with Long-Term Structure Using Constraint Programming and Transformer-Based Decoders"](https://filuta.ai/papers/CompAI_2025_paper_7.pdf).

---

## Overview

The goal of this project is to generate symbolic music (melodies) that is:

- **Style-consistent**, via the CMT model (see CMT [code](https://github.com/ckycky3/CMT-pytorch) and [paper](https://ieeexplore.ieee.org/abstract/document/9376975))
- **Musically coherent**, via explicit constraints enforced at inference time by the MiniCPBP constraint programming solver (see MiniCPBP [code](https://github.com/PesantGilles/MiniCPBP) and [paper](https://jair.org/index.php/jair/article/view/11487)).

This project uses the **GeAI-BLAnC** neurosymbolic framework, see the [IJCAI 2025 Conference paper](https://www.ijcai.org/proceedings/2025/0293.pdf) and [code](https://github.com/cravethedave/MiniCPBP/tree/ijcai-2025)

## Repository structure

```text
Music_Generation/
  ├── CMT_CPBP/
  │   └── ...    # neurosymbolic music generation code (CMT + MiniCPBP)
  └── Pattern_Detection/   # to be added later