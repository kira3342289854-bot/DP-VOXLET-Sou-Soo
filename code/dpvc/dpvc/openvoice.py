import torch
import random
import os
import tempfile

from openvoice import se_extractor
from openvoice.api import BaseSpeakerTTS, ToneColorConverter
from huggingface_hub import hf_hub_download

from . import utils
from . import VoiceControlWrapper

HF_REPO_ID = "myshell-ai/OpenVoiceV2"

class OpenVoiceWrapper(VoiceControlWrapper):
    def __init__(self, ckpt_converter_dir=None, device=None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        if ckpt_converter_dir is None:
            ckpt_converter_dir = os.getenv("OPENVOICE_CKPT_DIR")

        if ckpt_converter_dir and os.path.exists(os.path.join(ckpt_converter_dir, "checkpoint.pth")):
            config_path = os.path.join(ckpt_converter_dir, "config.json")
            ckpt_file = os.path.join(ckpt_converter_dir, "checkpoint.pth")
        else:
            config_path = hf_hub_download(repo_id=HF_REPO_ID, filename="converter/config.json")
            ckpt_file = hf_hub_download(repo_id=HF_REPO_ID, filename="converter/checkpoint.pth")

        tone_color_converter = ToneColorConverter(config_path, device=self.device)
        tone_color_converter.load_ckpt(ckpt_file)
        self.tone_color_converter = tone_color_converter

    def get_vae_config(self):
        local_path = os.path.dirname(os.path.abspath(__file__))
        vae_path = f'{local_path}/openvoice_embedding_vae.pt'

        config = {
            'checkpoint_path': vae_path,
            'latent_dim': 6,
            'input_dim': 256,
            'clip_threshold': 10.0,
            'post_clip_threshold': 10.0
        }
        return config

    def extract_embedding(self, source_file) -> torch.Tensor:
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                source_se, _ = se_extractor.get_se(
                    source_file, self.tone_color_converter,
                    target_dir=tmp_dir, vad=True
                )
                return source_se
            except (AssertionError, NotImplementedError):
                # Fallback for clips shorter than 5s where OpenVoice's
                # split_audio_vad computes round(dur / 10.0) == 0
                return self.tone_color_converter.extract_se([source_file])

    def inference(self, source_file, output_file, source_embedding, target_embedding):
        self.tone_color_converter.convert(
            audio_src_path=source_file, 
            src_se=source_embedding,
            tgt_se=target_embedding.unsqueeze(-1),
            output_path=output_file)
