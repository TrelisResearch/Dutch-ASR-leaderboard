"""Loader and batched 480 ms causal chunked inference for Trelis/streaming-transcription-1.

Trelis/streaming-transcription-1 is a 2.03B-parameter (305M 24-layer audio encoder + 1.72B 28-layer
decoder) causal streaming ASR model across 20 languages. The audio encoder processes non-overlapping
48-mel-frame (480 ms) chunks into 6 acoustic tokens per chunk (12.5 Hz) with block-causal sliding-window
self-attention (left_ctx=96 tokens = 16 chunks = 7.68 s).

The checkpoint supports two transcription styles via the system prompt:
  - verbatim (default): keeps fillers and repetitions, matching verbatim benchmark references.
  - clean (--clean_mode): omits verbal fillers and accidental repetitions, matching SPGISpeech references.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import (
    AutoTokenizer,
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    WhisperFeatureExtractor,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig

SAMPLE_RATE = 16_000
CHUNK_MEL_FRAMES = 48  # 480 ms at 100 Hz mel frame rate
TOKENS_PER_CHUNK = 6   # 12.5 Hz acoustic token rate
DEFAULT_LEFT_CTX = 96  # 16 chunks = 7.68 s causal sliding window
MAX_SEGMENT_SAMPLES = int(28.8 * SAMPLE_RATE)  # 60 chunks = 28.8 s
VALLEY_FRAME_SAMPLES = int(0.03 * SAMPLE_RATE)

ISO_TO_LANGUAGE = {
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def remap_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("thinker.audio_tower.proj1."):
            nk = k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
        elif k.startswith("thinker.audio_tower.proj2."):
            nk = k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
        elif k.startswith("thinker.audio_tower."):
            nk = k.replace("thinker.audio_tower.", "model.audio_tower.")
        elif k.startswith("thinker.model."):
            nk = k.replace("thinker.model.", "model.language_model.")
        elif k.startswith("thinker.lm_head."):
            nk = k.replace("thinker.lm_head.", "lm_head.")
        else:
            nk = k
        out[nk] = v
    return out


def build_config(raw_cfg: dict) -> Qwen3ASRConfig:
    if "thinker_config" in raw_cfg:
        tc = raw_cfg["thinker_config"]
        ac_raw, tcfg_raw = tc["audio_config"], tc["text_config"]
        audio_token_id = tc.get("audio_token_id", 151676)
    else:
        ac_raw, tcfg_raw = raw_cfg["audio_config"], raw_cfg["text_config"]
        audio_token_id = raw_cfg.get("audio_token_id", 151676)
    audio_cfg = Qwen3ASREncoderConfig(
        num_mel_bins=ac_raw.get("num_mel_bins", 128),
        encoder_layers=ac_raw.get("encoder_layers", 24),
        encoder_attention_heads=ac_raw.get("encoder_attention_heads", 16),
        encoder_ffn_dim=ac_raw.get("encoder_ffn_dim", 4096),
        d_model=ac_raw.get("d_model", 1024),
        dropout=0.0,
        attention_dropout=0.0,
        activation_function=ac_raw.get("activation_function", "gelu"),
        activation_dropout=0.0,
        scale_embedding=ac_raw.get("scale_embedding", False),
        n_window=ac_raw.get("n_window", 50),
        output_dim=ac_raw.get("output_dim", 2048),
        n_window_infer=ac_raw.get("n_window_infer", 800),
        downsample_hidden_size=ac_raw.get("downsample_hidden_size", 480),
        max_position_embeddings=13,
    )
    text_cfg = Qwen3Config(
        vocab_size=tcfg_raw["vocab_size"],
        hidden_size=tcfg_raw["hidden_size"],
        intermediate_size=tcfg_raw["intermediate_size"],
        num_hidden_layers=tcfg_raw["num_hidden_layers"],
        num_attention_heads=tcfg_raw["num_attention_heads"],
        num_key_value_heads=tcfg_raw["num_key_value_heads"],
        head_dim=tcfg_raw.get("head_dim", 128),
        hidden_act=tcfg_raw.get("hidden_act", "silu"),
        max_position_embeddings=tcfg_raw.get("max_position_embeddings", 65536),
        rms_norm_eps=tcfg_raw.get("rms_norm_eps", 1e-6),
        rope_theta=tcfg_raw.get("rope_theta", 1000000),
        tie_word_embeddings=tcfg_raw.get("tie_word_embeddings", True),
    )
    return Qwen3ASRConfig(
        audio_config=audio_cfg,
        text_config=text_cfg,
        audio_token_id=audio_token_id,
        tie_word_embeddings=True,
    )


def split_long_audio(wav: np.ndarray, max_samples: int = MAX_SEGMENT_SAMPLES) -> list[np.ndarray]:
    """Split recordings longer than 28.8 s (e.g. VoiceCodeBench) at quiet energy valleys."""
    total = len(wav)
    if total <= max_samples:
        return [wav]
    chunks: list[np.ndarray] = []
    pos = 0
    min_search = int(max_samples * 0.72)
    while pos < total:
        end = min(total, pos + max_samples)
        if end < total:
            search_start = pos + min_search
            best_cut = end
            best_rms = float("inf")
            for f_start in range(search_start, end - VALLEY_FRAME_SAMPLES + 1, VALLEY_FRAME_SAMPLES):
                frame = wav[f_start : f_start + VALLEY_FRAME_SAMPLES]
                rms = float(np.sqrt(np.mean(frame * frame)))
                if rms < best_rms:
                    best_rms = rms
                    best_cut = f_start + VALLEY_FRAME_SAMPLES // 2
            end = best_cut
        chunks.append(wav[pos:end])
        pos = end
    return chunks


class CausalChunkedEncoder(nn.Module):
    """480 ms causal chunked encoder (48 mel frames -> 6 tokens/chunk at 12.5 Hz, left_ctx=96)."""

    def __init__(self, audio_tower: nn.Module, projector: nn.Module, left_ctx: int = DEFAULT_LEFT_CTX):
        super().__init__()
        self.audio_tower = audio_tower
        self.projector = projector
        self.left_ctx = left_ctx
        self.d_model = int(audio_tower.config.d_model)

    def encode_batch(self, input_features: torch.Tensor, input_features_mask: torch.Tensor):
        B, M, T_mel = input_features.shape
        at = self.audio_tower
        mel_lens = input_features_mask.sum(-1).to(torch.long)
        chunk_len = CHUNK_MEL_FRAMES
        rem = T_mel % chunk_len
        if rem != 0:
            input_features = F.pad(input_features, (0, chunk_len - rem), value=0.0)
            input_features_mask = F.pad(input_features_mask, (0, chunk_len - rem), value=0)
            T_mel = input_features.shape[-1]
        num_chunks = T_mel // chunk_len
        chunked = (
            input_features.view(B, M, num_chunks, chunk_len)
            .permute(0, 2, 1, 3)
            .reshape(B * num_chunks, 1, M, chunk_len)
        )
        c = F.gelu(at.conv2d3(F.gelu(at.conv2d2(F.gelu(at.conv2d1(chunked))))))
        _, C, Fb, ts = c.shape
        c = at.conv_out(c.permute(0, 3, 1, 2).contiguous().view(B * num_chunks, ts, C * Fb))
        c = c + at.positional_embedding.positional_embedding[:ts].to(c.dtype)
        x = c.view(B, num_chunks * ts, self.d_model)
        out_lens = torch.clamp(((mel_lens + chunk_len - 1) // chunk_len) * ts, min=ts, max=num_chunks * ts)

        T = x.shape[1]
        q_idx = torch.arange(T, device=x.device)[:, None]
        k_idx = torch.arange(T, device=x.device)[None, :]
        q_end = ((q_idx // ts) + 1) * ts - 1
        base_mask = (k_idx <= q_end) & (k_idx >= (q_idx - self.left_ctx))
        key_valid = torch.arange(T, device=x.device)[None, :] < out_lens[:, None]
        mask = (base_mask.unsqueeze(0) & key_valid.unsqueeze(1)) | torch.eye(
            T, dtype=torch.bool, device=x.device
        ).unsqueeze(0)
        attn_mask = mask.unsqueeze(1)

        h = x
        for layer in at.layers:
            h_norm = layer.self_attn_layer_norm(h)
            sa = layer.self_attn
            q = sa.q_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            k = sa.k_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            v = sa.v_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            h = h + sa.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_model))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        return self.projector(at.ln_post(h)), out_lens


class TrelisStreamingTranscriber:
    """Self-contained batched 480 ms causal streaming transcriber."""

    def __init__(
        self,
        model: Qwen3ASRForConditionalGeneration,
        fe: WhisperFeatureExtractor,
        tok,
        *,
        device: torch.device,
        dtype: torch.dtype,
        clean_mode: bool = False,
        left_ctx: int = DEFAULT_LEFT_CTX,
    ):
        self.model = model
        self.fe = fe
        self.tok = tok
        self.device = device
        self.dtype = dtype
        self.clean_mode = clean_mode
        self.encoder = (
            CausalChunkedEncoder(model.model.audio_tower, model.model.multi_modal_projector, left_ctx=left_ctx)
            .to(device)
            .eval()
        )
        self.lm = model.model.language_model
        self.lm_head = model.lm_head
        self.embed = self.lm.get_input_embeddings()
        self.eos_ids = {151643, 151645}

        mode_str = "clean" if clean_mode else "verbatim"
        prefix_ids = tok.encode(
            f"<|im_start|>system\nmode={mode_str}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False
        )
        audio_bos_id = tok.convert_tokens_to_ids("<|audio_start|>")
        audio_eos_id = tok.convert_tokens_to_ids("<|audio_end|>")
        with torch.inference_mode():
            self.p_emb = self.embed(torch.tensor([prefix_ids], device=device, dtype=torch.long))
            self.bos_emb = self.embed(torch.tensor([[audio_bos_id]], device=device, dtype=torch.long))
            self.eos_emb = self.embed(torch.tensor([[audio_eos_id]], device=device, dtype=torch.long))
            self.pad_emb = self.embed(torch.tensor([[151643]], device=device, dtype=torch.long))
            self.suffix_embs: dict[str, torch.Tensor] = {}
            for code, name in ISO_TO_LANGUAGE.items():
                s_ids = tok.encode(
                    f"<|im_end|>\n<|im_start|>assistant\nlanguage {name}<asr_text>", add_special_tokens=False
                )
                self.suffix_embs[code] = self.embed(torch.tensor([s_ids], device=device, dtype=torch.long))
            auto_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            self.suffix_embs["auto"] = self.embed(torch.tensor([auto_ids], device=device, dtype=torch.long))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def _decode_segments(self, wavs: list[np.ndarray], language: str, max_new_tokens: int = 256) -> list[str]:
        if not wavs:
            return []
        s_emb = self.suffix_embs.get(language, self.suffix_embs["auto"])
        mel_out = self.fe(
            wavs,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            truncation=False,
            return_attention_mask=True,
        )
        feats = mel_out["input_features"].to(device=self.device, dtype=self.dtype)
        mask = mel_out["attention_mask"].to(device=self.device)
        h, out_lens = self.encoder.encode_batch(feats, mask)

        B = len(wavs)
        seqs = [
            torch.cat([self.p_emb, self.bos_emb, h[b : b + 1, : int(out_lens[b].item()), :], self.eos_emb, s_emb], dim=1)
            for b in range(B)
        ]
        max_len = max(s.shape[1] for s in seqs)
        padded = self.pad_emb.expand(B, max_len, -1).clone()
        attn_mask = torch.zeros((B, max_len), device=self.device, dtype=torch.long)
        for b, s in enumerate(seqs):
            L = s.shape[1]
            padded[b, max_len - L :] = s[0]
            attn_mask[b, max_len - L :] = 1
        pos_ids = (attn_mask.cumsum(-1) - 1).clamp(min=0)

        out = self.lm(
            inputs_embeds=padded,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
            return_dict=True,
        )
        kv = out.past_key_values
        next_tok = torch.argmax(self.lm_head(out.last_hidden_state[:, -1:, :]), dim=-1)

        gen_tokens: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        cur_pos = pos_ids[:, -1:]
        for _ in range(max_new_tokens):
            t_list = next_tok[:, 0].tolist()
            all_done = True
            for b, tid in enumerate(t_list):
                if not finished[b]:
                    if tid in self.eos_ids:
                        finished[b] = True
                    else:
                        gen_tokens[b].append(tid)
                        all_done = False
            if all_done:
                break
            cur_pos = cur_pos + 1
            attn_mask = torch.cat([attn_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
            step_emb = self.embed(next_tok)
            out = self.lm(
                inputs_embeds=step_emb,
                attention_mask=attn_mask,
                position_ids=cur_pos,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            next_tok = torch.argmax(self.lm_head(out.last_hidden_state[:, -1:, :]), dim=-1)

        results: list[str] = []
        for tids in gen_tokens:
            txt = self.tok.decode(tids, skip_special_tokens=True)
            if "<asr_text>" in txt:
                txt = txt.split("<asr_text>", 1)[-1]
            results.append(txt.strip())
        return results

    @torch.inference_mode()
    def transcribe(
        self,
        audios: Sequence[np.ndarray],
        *,
        language: str = "en",
        batch_size: int = 32,
        max_new_tokens: int = 256,
    ) -> list[str]:
        flat_segments: list[np.ndarray] = []
        owners: list[int] = []
        for idx, wav in enumerate(audios):
            arr = np.asarray(wav, dtype=np.float32)
            for seg in split_long_audio(arr, max_samples=MAX_SEGMENT_SAMPLES):
                flat_segments.append(seg)
                owners.append(idx)

        order = sorted(range(len(flat_segments)), key=lambda i: len(flat_segments[i]))
        seg_preds = [""] * len(flat_segments)
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_wavs = [flat_segments[i] for i in batch_idx]
            preds = self._decode_segments(batch_wavs, language=language, max_new_tokens=max_new_tokens)
            for i, p in zip(batch_idx, preds):
                seg_preds[i] = p

        joined: list[list[str]] = [[] for _ in range(len(audios))]
        for owner, pred in zip(owners, seg_preds):
            if pred:
                joined[owner].append(pred)
        return [" ".join(parts).strip() for parts in joined]


def load(
    model_id: str = "Trelis/streaming-transcription-1",
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    clean_mode: bool = False,
    revision: str | None = None,
) -> TrelisStreamingTranscriber:
    device_obj = torch.device(device)
    snap = model_id if os.path.isdir(model_id) else snapshot_download(model_id, revision=revision)
    with open(os.path.join(snap, "config.json")) as f:
        cfg = build_config(json.load(f))
    sd: dict[str, torch.Tensor] = {}
    for sf_path in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        sd.update(remap_state_dict(load_file(sf_path, device="cpu")))
    model = Qwen3ASRForConditionalGeneration(cfg).to(dtype)
    model.load_state_dict(sd, strict=True)
    model = model.to(device_obj).eval()
    fe = WhisperFeatureExtractor.from_pretrained(snap)
    tok = AutoTokenizer.from_pretrained(snap)
    return TrelisStreamingTranscriber(
        model,
        fe,
        tok,
        device=device_obj,
        dtype=dtype,
        clean_mode=clean_mode,
        left_ctx=DEFAULT_LEFT_CTX,
    )
