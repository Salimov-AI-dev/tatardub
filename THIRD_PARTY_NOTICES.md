# Third-party notices

VoXtream3 uses the [VoXtream runtime](https://github.com/herimor/voxtream)
with local changes to the English registry and Windows eSpeak loading,
[VoXtream3 weights](https://huggingface.co/herimor/voxtream3) (CC BY-NC 4.0),
[Mimi](https://huggingface.co/kyutai/moshiko-pytorch-bf16) (CC BY 4.0 model card),
[ReDimNet2](https://github.com/PalabraAI/redimnet2) and eSpeak NG.
Downloaded locally for private evaluation with consent. No weights bundled.

Automatic character matching can load 3D-Speaker ERes2NetV2 from the
[sherpa-onnx speaker release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).
No weights are bundled. Local evaluation only pending review of the upstream
weights, training data and conversion terms.

The optional local polyphony pack uses NVIDIA Nemotron-3-Diarization
(OpenMDW 1.1) via a third-party NealCaren ONNX export and two third-party
codebucketsolutions SepFormer ONNX exports (model cards marked Apache-2.0).
See [model sources](docs/MODELS.md) and [pinned revisions](prototype/fetch_cast.py).
No model weights are distributed here. Research only pending upstream rights review.

The optional Windows accelerator uses SYSTRAN faster-whisper-large-v3,
Google YAMNet via mydubber-org, llama.cpp with Vulkan and PyTorch 2.8.0
with CUDA 12.6. See docs/LICENSES.md and prototype/fetch_gpu.py. The model
and runtime binaries are downloaded separately and are not vendored.

The optional Studio translator uses [Tencent Hy-MT3-30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B)
and the [Q3_K_M conversion](https://huggingface.co/mradermacher/Hy-MT3-30B-A3B-GGUF).
The upstream model is marked Apache-2.0. The external conversion revision and
SHA-256 are pinned in `prototype/fetch_dialogue.py`. Local evaluation only
pending review of the full pipeline. No weights are distributed here.

Offline quality trials use Tencent Hy-MT3-7B-GGUF (Apache-2.0), OpenBMB
VoxCPM2 and VoxCPM (Apache-2.0) and the Anadilorg Tatar TTS adapter (MIT).
See [model sources and restrictions](docs/LICENSES.md) and
`prototype/trial_models.json` for the pinned files. Weights and recordings
are excluded from the repository.

The private direct speech experiment uses OmniVoice (Zhu et al., k2-fsa;
code Apache-2.0, pretrained weights CC-BY-NC), an ONNX conversion by
gluschenko and the ONNX Community export of the Higgs audio codec.
See docs/LICENSES.md for model links and deployment restrictions.

The optional voice study uses Seed-VC by Songting Liu / Plachta (Moonbox ONNX
export, GPL-3.0) and WavLM Base Plus SV by Microsoft (see UniSpeech LICENSE).
See docs/LICENSES.md and docs/VOICE_MATCH.md for source links and scope.

No third-party source code or model weights are vendored. Dependencies retain their original licenses.
The local study uses SYSTRAN faster-whisper-small, MyShell OpenVoice V2
(OpenVoiceOS-Model-Exports ONNX), pyannote WeSpeaker ResNet34-LM (ONNX Community),
Meta NLLB-200 distilled 600M and Silero CIS Base Nostress. Stereo vocal separation
uses Ultimate Vocal Remover's Voc_FT (Anjok07 and aufr33, KUIELab MDX-Net,
mirror by Hikari Tsai). The optional TIGER-DnR model is by Mohan Xu, Kai Li,
Guo Chen and Xiaolin Hu, with the ONNX export and quantization by audiojs.
Pinned revisions and
attribution links are documented in docs/LICENSES.md, prototype/fetch.py and
the adjacent laboratory manifests. The FFmpeg binary is a separate local download.
Model license research and public-use gates: ../tatardub/docs/LICENSES.md.
Python dependencies are recorded in uv.lock where applicable; dependency notices/SBOM review is pending.
MMS benchmark outputs require the model attribution and CC-BY-NC-4.0 context in the report.
