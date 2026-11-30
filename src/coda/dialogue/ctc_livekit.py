"""CTC models as WhisperLiveKit LocalAgreement ASR backends.

Implements the interface WLK's own backends implement (see
whisperlivekit/local_agreement/backends.py, e.g. FasterWhisperASR), so the
LocalAgreement policy streams these models exactly as it streams Whisper.
Each model only has to decode a buffer into (word, start, end) tuples; the
shared base turns those into WLK tokens and segment ends.
"""
from typing import List

import numpy as np
import torch
from whisperlivekit.local_agreement.backends import ASRBase
from whisperlivekit.timed_objects import ASRToken

from .indic_conformer import IndicConformerTranscriber, load_model

SAMPLE_RATE = 16000


class CTCWordASR(ASRBase):
    """Base for CTC models that give per-word timestamps.

    Subclasses set MIN_SAMPLES and PAUSE_SEC and implement load_model() and
    _decode(audio) -> [(word, start, end), ...] with times in seconds.
    """
    # As faster-whisper: each word carries its own leading space
    sep = ""
    # Shortest buffer the model accepts; shorter ones decode to no words
    MIN_SAMPLES: int
    # Pause after a word that makes its end a segment end (segments_end_ts)
    PAUSE_SEC: float

    def _decode(self, audio: np.ndarray) -> list:
        raise NotImplementedError("must be implemented in the child class")

    def transcribe(self, audio: np.ndarray, init_prompt: str = "") -> list:
        """Return [(word, start, end), ...] for a float32 16 kHz buffer.

        CTC decoding has no text conditioning, so init_prompt is unused.
        """
        if len(audio) < self.MIN_SAMPLES:
            return []
        return self._decode(np.asarray(audio, dtype=np.float32))

    def ts_words(self, words) -> List[ASRToken]:
        # CTC gives no word probability, so confidence validation never fires
        # and words commit on LocalAgreement alone. A word whose start is None
        # (IndicConformer, when a buffer opens mid-word) starts at the buffer
        # start, where its audio begins.
        return [ASRToken(0.0 if start is None else start, end, " " + word)
                for word, start, end in words]

    def segments_end_ts(self, words) -> List[float]:
        # CTC has no segments, and WLK trims its buffer at a segment end. A
        # word end counts as one only when a pause follows it, so trims land
        # in silence rather than mid-phrase; the last word's end is kept, as a
        # Whisper segment's end would be
        ends = [a_end for (_, _, a_end), (_, b_start, _) in zip(words, words[1:])
                if b_start - a_end >= self.PAUSE_SEC]
        return ends + [words[-1][2]] if words else []

    def use_vad(self):
        # The models have no VAD of their own; WLK's VAC runs independently
        pass


class IndicConformerASR(CTCWordASR):
    """AI4Bharat's IndicConformer, CTC decoder with word timestamps.

    Only CTC decoding is used: it returns per-word timestamps, RNNT doesn't.
    """
    # The preprocessor's STFT pads 256 samples per side and raises on input
    # that isn't longer than that; Whisper pads every input to 30 s instead
    MIN_SAMPLES = 257
    # Chosen from measured gaps between words on the Bengali COD clips (set 1):
    # >= 0.2 s every ~14 words; over two real-time runs each it gave WER 0.135
    # against 0.157 for cutting at every word end
    PAUSE_SEC = 0.2

    def __init__(self, lan, **kwargs):
        if lan not in IndicConformerTranscriber.LANGUAGES:
            raise ValueError(f"IndicConformer doesn't support language {lan!r}")
        super().__init__(lan, **kwargs)

    def load_model(self, model_size=None, cache_dir=None, model_dir=None):
        return load_model()

    def _decode(self, audio):
        wav = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad():
            _, words = self.model(wav, self.original_language, "ctc",
                                  compute_timestamps="w")
        return words[0]


class W2VBertZuluASR(CTCWordASR):
    """A w2v-BERT 2.0 CTC fine-tune for Zulu, with word offsets.

    https://huggingface.co/badrex/w2v-bert-2.0-zulu-asr
    """
    REPO = "badrex/w2v-bert-2.0-zulu-asr"
    REVISION = "9855bac28489def178407fb385710e8cc519a87f"
    LANGUAGE = "zu"
    # The feature extractor needs one 25 ms window; 320 samples raise
    MIN_SAMPLES = 400
    # Its 20 ms frames give larger gaps than IndicConformer's (median 0.18 s on
    # the Zulu COD clips), so 0.7 s (Bengali's cut density) was tried too; over
    # two real-time runs each, 0.2 s gave WER 0.175 against 0.213
    PAUSE_SEC = 0.2

    def __init__(self, lan, **kwargs):
        if lan != self.LANGUAGE:
            raise ValueError(f"{self.REPO} only transcribes {self.LANGUAGE!r}, "
                             f"not {lan!r}")
        super().__init__(lan, **kwargs)

    def load_model(self, model_size=None, cache_dir=None, model_dir=None):
        from transformers import AutoModelForCTC, AutoProcessor

        from coda.config import settings
        # As the whisper backend resolves dialogue.device: passed to torch as
        # given (e.g. cpu, cuda, mps), with cpu when cuda isn't available
        requested = (settings.dialogue.device or "cpu").lower()
        self.device = "cpu" if requested == "cuda" \
            and not torch.cuda.is_available() else requested
        self.processor = AutoProcessor.from_pretrained(self.REPO,
                                                       revision=self.REVISION)
        return AutoModelForCTC.from_pretrained(
            self.REPO, revision=self.REVISION).to(self.device).eval()

    def _decode(self, audio):
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE,
                                return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        # Offsets are in output frames; one frame spans this much audio
        frame_sec = len(audio) / SAMPLE_RATE / logits.shape[1]
        words = self.processor.tokenizer.decode(
            ids, output_word_offsets=True).word_offsets
        return [(w["word"], w["start_offset"] * frame_sec,
                 w["end_offset"] * frame_sec) for w in words]
