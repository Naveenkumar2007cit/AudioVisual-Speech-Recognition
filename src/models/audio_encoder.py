"""Audio encoder and baseline CTC speech recognizer using Wav2Vec2."""

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC, Wav2Vec2Processor

from config.settings import AUDIO_SAMPLE_RATE


class AudioEncoder(nn.Module):
    """Wraps a pretrained Wav2Vec2ForCTC model for feature extraction and audio-only ASR."""

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base-960h",
        device: Optional[str] = None,
        freeze_feature_extractor: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device_str)
        if freeze_feature_extractor:
            self.model.freeze_feature_encoder()
        self.hidden_size: int = self.model.config.hidden_size

    @classmethod
    def from_config(cls, config: Wav2Vec2Config, processor: Wav2Vec2Processor, device: str = "cpu") -> "AudioEncoder":
        """Construct an AudioEncoder from an in-memory config (useful for unit tests)."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.model_name = "custom-config"
        obj.device_str = device
        obj.processor = processor
        obj.model = Wav2Vec2ForCTC(config).to(device)
        obj.hidden_size = config.hidden_size
        return obj

    def forward(self, input_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (hidden_states, logits) for a batch of 16 kHz waveforms."""
        outputs = self.model(input_values=input_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-1]
        return hidden_states, outputs.logits

    @torch.inference_mode()
    def transcribe(
        self,
        waveform: Union[np.ndarray, torch.Tensor],
        sample_rate: int = AUDIO_SAMPLE_RATE,
    ) -> str:
        """Transcribe a single 1D waveform using greedy CTC decoding."""
        self.model.eval()
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().numpy()

        inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs.input_values.to(self.device_str)
        _, logits = self.forward(input_values)
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]
        return transcription.strip().lower()
