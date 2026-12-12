# OtoScreen Integrated Project

This repository is the consolidated research release for the OtoScreen otoscopic analysis workflow. It combines the two visual-analysis packages supplied with this release and the local retrieval-augmented reporting agent into one project with one source of documentation.

The design follows the accompanying paper, *OtoScreen: A Deep Learning-Based Hardware-Software Otoscopic System for Intelligent Diagnosis of Middle Ear Diseases*. Classification and segmentation are trained independently, then used together at the system level: classification answers which disease is more likely, segmentation shows where the relevant anatomical structures are, and the agent retrieves local knowledge to organize an evidence-linked explanation.

## Top-Level Layout

```text
OtoScreen/
|-- classification/  15-class weak-gated otoscopic image classifier
|-- segementation/   EAR-DeepLab multi-structure segmentation release
|-- agent/      Local-only otoscopy RAG agent and knowledge corpus
`-- README.md   This unified documentation
```

All module-specific README files were intentionally removed. The original code, release configurations, checksums, metadata, and checkpoints remain in their respective modules.

## Model Weights Download

The released checkpoints are not stored in this Git repository; they are distributed through Hugging Face at [ZJYUESTC/OtoScreen](https://huggingface.co/ZJYUESTC/OtoScreen). Download them into the paths the scripts expect.

| Module | Checkpoint (repo path) | Hugging Face file | Size |
| --- | --- | --- | --- |
| Classification | `classification/weights/final_weak_gated_best.pth` | [classification/final_weak_gated_best.pth](https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/classification/final_weak_gated_best.pth) | 187.81 MB |
| Segmentation | `segementation/weights/E23_best_model.pth` | [segmentation/E23_best_model.pth](https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/segmentation/E23_best_model.pth) | 334.05 MB |

Download with plain HTTPS:

```powershell
New-Item -ItemType Directory -Force .\classification\weights | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/classification/final_weak_gated_best.pth?download=true' -OutFile .\classification\weights\final_weak_gated_best.pth

New-Item -ItemType Directory -Force .\segementation\weights | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/segmentation/E23_best_model.pth?download=true' -OutFile .\segementation\weights\E23_best_model.pth
```

Download with the Hugging Face CLI (`hf`):

```powershell
python -m pip install -U huggingface_hub
hf download ZJYUESTC/OtoScreen classification/final_weak_gated_best.pth --local-dir .\downloads
hf download ZJYUESTC/OtoScreen segmentation/E23_best_model.pth --local-dir .\downloads
```

Verify the downloads against the published SHA-256 digests:

```text
acd9284b25e3e51cfc0325f94aa025fa5c7c42705d9f77071f4f957c427b1808  final_weak_gated_best.pth
af17cb1f3fcd4d9680d6a36fa077646ffdbc70c5811df6012a9b53d83efd71d0  E23_best_model.pth
```

```powershell
Get-FileHash .\classification\weights\final_weak_gated_best.pth -Algorithm SHA256
Get-FileHash .\segementation\weights\E23_best_model.pth -Algorithm SHA256
```

## System Workflow

```mermaid
flowchart LR
    A[Otoscope image or selected video key frame] --> B[Quality control and preprocessing]
    B --> C[Classification: 15-class prediction]
    B --> D[Segmentation: 8-class anatomical mask]
    C --> E[Structured screening context]
    D --> E
    E --> F[agent: local retrieval and report composition]
    F --> G[Source-linked auxiliary report]
```

The paper describes portable hardware and a mobile application around this pipeline, but neither the hardware firmware nor the mobile application is included in this export. The visual models do not share features or train jointly. Segmentation is visualization evidence and is not a direct causal input to the classifier.

## Module Summary

### Classification (`classification`)

The classifier uses an EfficientNetV2-S global branch plus Top-K local evidence and bounded weak-gated fusion. It preserves global image representation as the primary decision and allows local regions to make only controlled corrections, reducing interference from reflection, cerumen, blur, and view deviation.

- Task: 15-class single-label otoscopic image classification.
- Input: resize to 640; crop to 576 for test-time augmentation.
- Local evidence: Top-K feature selection, configured with `K=3`.
- Fusion: weak-gated global-local fusion with `alpha_max=0.15477` in `configs/final_config.json`.
- Released checkpoint: `classification/weights/final_weak_gated_best.pth` ([download from Hugging Face](https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/classification/final_weak_gated_best.pth)).
- Reported release metrics: mAP 0.916019, accuracy 0.949398, macro F1 0.878326.
- Paper-reported test results on 415 images: mAP 91.60%, Top-1 accuracy 94.94%, Top-3 accuracy 98.80%, and ECE reduced to 0.0414.

The supported classes are:

```text
normal
secretory_otitis_media
acute_otitis_media
chronic_otitis_media
poor_ventilation
bullous_myringitis
tympanic_perforation
tympanic_tube
tympanosclerosis
ear_canal_cerumen
adhesive_otitis_media
cholesteatoma
fungal_otitis_externa
tympanic_hemotympanum
ear_canal_foreign_body
```

### Segmentation (`segementation`)

EAR-DeepLab extends DeepLabV3-ResNet50 with boundary-guided weak-gated fusion, boundary confusion-aware supervision, and a prototype-discriminative head focused on the three small confusing structures: short process of malleus, handle of malleus, and umbo. It follows the same global-dominance and controlled-local-correction principle as the classifier, but performs pixel-level anatomical localization.

- Task: 8-class semantic segmentation: background plus seven anatomical structures.
- Architecture: DeepLabV3-ResNet50 with a high-resolution local branch and post-ASPP boundary weak-gated fusion.
- Final experiment: `E23_highres_postaspp_boundary_guided_proto_focuscls`.
- Released checkpoint: `segementation/weights/E23_best_model.pth` ([download from Hugging Face](https://huggingface.co/ZJYUESTC/OtoScreen/resolve/main/segmentation/E23_best_model.pth)).
- Initialization checkpoint: `segementation/weights/deeplabv3_resnet50_coco.pth`.
- Best epoch: 148.
- Reported release metrics: test mIoU 0.6928766 and test mDice 0.8115814.
- Paper-reported test results on 55 images: mIoU 0.6929 and mDice 0.8116.

Foreground structure classes are `Pars tensa`, `Pars flaccida`, `Short process of malleus`, `Handle of malleus`, `Umbo`, `Cone of light`, and `Cerumen`.

The `code/dual_branch_weak_gate_suite/` directory retains the wider ablation suite, including boundary, affinity, prototype, frozen-backbone, and copy-paste experiments. The standard released workflow is E23; optional DINOv2, SAM, and affinity extras are not required for its default inference path.

### Local Agent (`agent`)

The agent is a self-contained local RAG package. It takes a de-identified `ScreeningContext` containing upstream classifier output, confidence, media type, quality status, optional segmentation summary, and Top-3 candidates. It normalizes labels, retrieves source-attributed evidence from local JSON knowledge files, and produces deterministic Markdown reports or follow-up answers.

- Knowledge corpus: 58 disease records and 19 landmark records.
- Retrieval: exact diagnosis-topic route plus local BM25 ranking over field-level evidence.
- Input compatibility: model labels, canonical English topics, Chinese diagnosis labels, and Chinese symptom/landmark query expansion.
- Output: Markdown, cited evidence, retrieval metadata, and an escalation flag.
- Runtime: Python standard library only; no database, HTTP client, cloud SDK, API key, external LLM, or image inference.

The paper describes a Qwen-VL knowledge-retrieval agent. This release intentionally substitutes the previously prepared local-only RAG implementation, so it is reproducible offline and does not contain a Qwen-VL client or API integration. The agent never replaces visual predictions or clinical judgment.

## Installation

Python 3.10 or newer is recommended. The classifier and segmentation modules use PyTorch 2.6 / torchvision 0.21; use a CUDA-matched PyTorch installation when GPU acceleration is required.

The visual modules carry their own requirement files because the classifier needs additional image-processing and evaluation packages. The agent has no third-party runtime dependency.

```powershell
cd classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```powershell
cd ..\segementation
python -m pip install -r requirements.txt
```

```powershell
cd ..\agent
python -m pip install -e .
```

## Inference and Evaluation

### Classification

The classifier expects a Pascal VOC-style single-label dataset. Each XML annotation must contain one object whose name is one of the 15 labels listed above.

```text
VOCdevkit/VOC2007/
|-- Annotations/
|-- JPEGImages/
`-- ImageSets/Main/
    |-- train.txt
    |-- val.txt
    `-- test.txt
```

Evaluate the released classifier checkpoint:

```powershell
cd classification
python test.py `
  --data-root .\data\VOCdevkit\VOC2007 `
  --checkpoint .\weights\final_weak_gated_best.pth `
  --output-dir .\results\test `
  --device cuda:0 `
  --tta-crops 5
```

Use `--device cpu --tta-crops 0` for a slower CPU, single-view evaluation. The test script writes aggregate/per-class metrics, CSV predictions, and NPZ inference outputs. Train with `train.py`; the final preset is documented in `classification/configs/final_config.json`.

### Segmentation

The segmentation training/evaluation code expects this dataset arrangement, which is not distributed in the release:

```text
label_test/data_dataset_voc/
|-- JPEGImages/
|-- SegmentationClass/
`-- ImageSets/Segmentation/
    |-- train.txt
    |-- val.txt
    `-- test.txt
```

Run single-image inference with the released E23 checkpoint:

```powershell
cd segementation
python .\code\infer.py `
  --image path\to\image.jpg `
  --output-mask .\outputs\mask.png `
  --output-color-mask .\outputs\mask_color.png `
  --weights .\weights\E23_best_model.pth
```

Evaluate or retrain E23:

```powershell
python .\code\dual_branch_weak_gate_suite\test.py `
  --experiment E23_highres_postaspp_boundary_guided_proto_focuscls `
  --data-path path\to\label_test `
  --weights .\weights\E23_best_model.pth

python .\code\dual_branch_weak_gate_suite\train.py `
  --experiment E23_highres_postaspp_boundary_guided_proto_focuscls `
  --data-path path\to\label_test `
  --coco-weights .\weights\deeplabv3_resnet50_coco.pth `
  --output-root .\ablation_runs
```

### Agent

Inspect the local corpus, retrieve evidence, generate a report, or answer a follow-up question:

```powershell
cd agent
otoscope-rag inspect
otoscope-rag retrieve --query "ear pain and fever" --top-k 3
otoscope-rag report --context .\examples\screening_context.json
otoscope-rag ask --context .\examples\screening_context.json --question "What symptoms warrant timely review?"
```

For an editable source-tree run without installation:

```powershell
$env:PYTHONPATH = "src"
python -m otoscope_rag_agent inspect
python -m unittest discover -s tests -v
```

## Integration Contract

Use the two model outputs to create a compact, de-identified context for the agent. Do not include patient identifiers, full examination records, or raw media in the agent context.

```json
{
  "diagnosis": "acute_otitis_media",
  "confidence": 0.93,
  "media_type": "image",
  "quality_status": "ok",
  "summary": "De-identified visual-model summary.",
  "segmentation_summary": "Tympanic membrane landmarks were visible.",
  "top3": [
    {"label": "acute_otitis_media", "probability": 0.93},
    {"label": "secretory_otitis_media", "probability": 0.04}
  ]
}
```

For video, perform valid-frame selection before invoking either visual branch. The selected representative frame(s), class probabilities, confidence, and a short segmentation summary should then be supplied to the reporting layer. The agent does not perform image inference, video decoding, key-frame selection, device control, or user-data storage.

## Release Scope and Safety

- Included: source code, released model weights, configurations, metadata, checksums, local knowledge corpus, and tests for the local agent.
- Excluded: training datasets, patient images, raw examination records, mobile application, hardware firmware, device communication code, cloud APIs, Qwen-VL credentials, and cloud storage.
- Performance numbers in this document are reported release/paper results, not measurements rerun during this consolidation.
- This software is for research and clinical decision-support evaluation. It is not a medical device, autonomous diagnostic system, treatment protocol, or replacement for qualified clinical assessment.
- No software license is supplied in the incoming releases. Confirm institutional approval and model/data redistribution rights, then add an explicit license before public publication.
