# Third-party notices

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
