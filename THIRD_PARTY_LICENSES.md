# Third-party licences

Swaraj includes Piper, which is GPL-3.0-or-later. Anyone who distributes Swaraj, free or paid,
must do so under the GPL and offer the complete source code. A closed-source commercial
version would need a different voice engine. This is a summary, not legal advice.

## Included in the application

| Component | Licence |
|---|---|
| Piper (piper-tts 1.9.3), including eSpeak NG | GPL-3.0-or-later |
| llama.cpp b13853, whisper.cpp v1.9.6 | MIT |
| ONNX Runtime, onnx-asr | MIT |
| NumPy, psutil, flatbuffers, protobuf | BSD-3-Clause / Apache-2.0 |
| sounddevice, PortAudio | MIT |
| Python, Tcl/Tk | PSF, Tcl/Tk (BSD-style) |
| Microsoft Visual C++ runtime | Microsoft redistributable terms |

## Downloaded by the user (not included)

| Model | Licence | Notes |
|---|---|---|
| Qwen 3.5 2B, 0.8B; Qwen 3 1.7B | Apache-2.0 | |
| Gemma 3 4B | Gemma Terms of Use | Has a prohibited-use policy; read it before commercial use |
| Whisper | MIT | |
| IndicConformer Marathi, Hindi | MIT (AI4Bharat) | ONNX export by OpenVoiceOS, partly compressed by us; shipped with the app |
| Marathi `mr_IN-google-medium` | CC BY-SA 4.0 (dataset OpenSLR 64) | Credit required; share alike |
| Hindi `hi_IN-rasa_female`, `rasa_male` | CC BY 4.0 (AI4Bharat Rasa) | Credit required |
| English `en_US-kristin`, `en_US-john` | Public domain (LibriVox) | |

The Hindi voices `pratham` and `priyamvada` were left out because they are non-commercial
(CC BY-NC-SA 4.0).
