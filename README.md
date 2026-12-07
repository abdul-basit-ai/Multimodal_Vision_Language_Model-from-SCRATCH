<div align="center">

# PaliGemma in PyTorch

A source-level study of how a vision encoder gives a language model access to an image.

</div>

> **Problem.** How can a decoder built for text answer a question about pixels?
>
> **Approach.** Split the image into patches, encode them with a SigLIP-style vision transformer, and project the resulting vectors into the Gemma decoder’s embedding space. The projected vectors take the place of image placeholders in the same sequence as the prompt.
>
> **What’s here.** Three PyTorch modules trace that path from input preparation to token logits. The repository is an architecture study with source notes and a partially wired model.

<div align="center">

[Architecture](#one-sequence-for-image-and-text) · [Source tour](#source-tour) · [Verification](#verification) · [Project notes](Paligemma%2C%20Vision%20Transformer%2C%20Multi%20Que.pdf)

</div>

## One sequence for image and text

The image and prompt start in different representations. The linear projector lets the two meet at the embedding level, where the decoder can process them together. The diagram shows the intended flow through the checked-in classes. The original PaliGemma design pairs a SigLIP-So400m vision encoder with a Gemma-2B decoder. [PaliGemma paper](https://arxiv.org/abs/2407.07726)

```mermaid
flowchart LR
    Image["RGB image"] --> Vision["Patch embeddings and SigLIP blocks"]
    Vision --> Project["Linear projection into text embedding space"]
    Prompt["Text prompt"] --> Embed["Token IDs and image placeholders"]
    Project --> Merge["Replace placeholders with image vectors"]
    Embed --> Merge
    Merge --> Gemma["Gemma decoder"]
    Gemma --> Logits["Vocabulary logits"]
    classDef vision fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef textpath fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef combined fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    class Image,Vision,Project vision
    class Prompt,Embed textpath
    class Merge,Gemma,Logits combined
```

The vision config declares a 224×224 input and 16×16 patches by default. A 14×14 grid therefore represents **196 image positions** before projection for that local configuration. The image size, patch size, and text dimensions are configuration fields. [Vision config](modelling_siglip.py#L6)

## Source tour

| Stage | File | What to look for |
| --- | --- | --- |
| Prepare inputs | [`processing_paligemma.py`](processing_paligemma.py) | Image resizing and normalization helpers, prompt construction, and special-token setup. |
| Encode patches | [`modelling_siglip.py`](modelling_siglip.py) | Convolutional patch embedding, learned position embedding, attention, and transformer blocks. |
| Fuse and decode | [`modelling_gemma.py`](modelling_gemma.py) | Image projection, placeholder replacement, grouped-query attention, rotary positions, key/value cache, and the vocabulary head. |
| Follow the derivations | [Project notes (PDF)](Paligemma%2C%20Vision%20Transformer%2C%20Multi%20Que.pdf) | The companion notes on PaliGemma, vision transformers, and attention. |

## Verification

A local Python syntax check parsed the Gemma module and reproduced syntax errors in the [SigLIP patch embedding](modelling_siglip.py#L45) and the [processor call](processing_paligemma.py#L86). Those errors currently block the full image-to-text path. You can reproduce the check from the repository root.

```sh
python -m py_compile modelling_gemma.py modelling_siglip.py processing_paligemma.py
```

Checkpoint loading and a generation entry point remain to be implemented. The repository contains source and notes, with no checked-in weights, training runs, benchmark results, or generated examples.

## References

- Lucas Beyer et al. [PaliGemma: A versatile 3B VLM for transfer](https://arxiv.org/abs/2407.07726)
- Google Research. [PaliGemma model and reference configurations](https://google-research.github.io/big_vision/big_vision/configs/proj/paligemma/)
- Umar Jamil. [Coding a Multimodal Vision Language Model from scratch in PyTorch](https://www.youtube.com/watch?v=vAmKB7iPkWw)
