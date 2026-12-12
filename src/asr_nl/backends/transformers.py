"""Transformers pipeline backend."""

import logging
import time

from .base import BaseBackend

logger = logging.getLogger(__name__)


class TransformersBackend(BaseBackend):
    """HuggingFace transformers pipeline backend (with native causal chunked streaming support for Trelis/streaming-transcription-1)."""
    
    def __init__(self, model_id: str, device: str = "cpu"):
        import torch

        self.model_id = model_id
        self._trelis = None
        if model_id.lower().startswith("trelis/streaming-transcription"):
            from . import trelis_streaming

            dev = torch.device("cuda:0" if device == "cuda" else "cpu")
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            logger.info(f"Loading 480 ms causal chunked streaming model {model_id} on {dev}")
            self._trelis = trelis_streaming.load(model_id, device=dev, dtype=dtype, clean_mode=False)
            self.pipe = None
            return

        from transformers import pipeline

        device_arg = 0 if device == "cuda" else -1
        torch_dtype = torch.float16 if device == "cuda" else torch.float32

        logger.info(f"Loading transformers pipeline for {model_id} on {device}")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device_arg,
            torch_dtype=torch_dtype,
            chunk_length_s=30,
        )
    
    def transcribe(self, audio: dict, language: str = "nl") -> tuple[str, float]:
        """Transcribe using transformers pipeline or Trelis streaming decoder."""
        array = audio["array"]
        sr = audio["sampling_rate"]
        duration = len(array) / sr
        
        t0 = time.perf_counter()

        if self._trelis is not None:
            import librosa
            import numpy as np

            wav = np.asarray(array, dtype=np.float32)
            if sr != 16000:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            text = self._trelis.transcribe([wav], language=language, batch_size=1)[0]
            rtf = (time.perf_counter() - t0) / duration if duration > 0 else 0.0
            return text, rtf
        
        try:
            out = self.pipe(
                {"array": array, "sampling_rate": sr},
                generate_kwargs={"language": language, "task": "transcribe"},
            )
        except TypeError:
            # CTC models don't accept generate_kwargs
            out = self.pipe({"array": array, "sampling_rate": sr})
        
        rtf = (time.perf_counter() - t0) / duration if duration > 0 else 0.0
        return out["text"], rtf

    def run_info(self) -> dict:
        import transformers
        return {"transformers_version": transformers.__version__}
