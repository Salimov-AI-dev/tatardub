"""Provider contracts. Concrete implementations must perform real inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class Separation:
    dialogue: Path
    background: Path


class SeparationProvider(Protocol):
    def separate(self, audio: Path, output: Path) -> Separation: ...


class ASRProvider(Protocol):
    def transcribe(self, audio: Path, language: str) -> list[Segment]: ...


class AlignmentProvider(Protocol):
    def align(self, audio: Path, segments: list[Segment]) -> list[Segment]: ...


class DiarizationProvider(Protocol):
    def diarize(self, audio: Path, segments: list[Segment]) -> list[Segment]: ...


class TranslationProvider(Protocol):
    def translate(self, segments: list[Segment], target: str) -> list[Segment]: ...


class TTSProvider(Protocol):
    def synthesize(self, text: str, output: Path, voice: str) -> Path: ...


class VoiceConversionProvider(Protocol):
    def convert(self, audio: Path, reference: Path, output: Path, consent_id: str) -> Path: ...
