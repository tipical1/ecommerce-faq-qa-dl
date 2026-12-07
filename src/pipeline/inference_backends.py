"""Local PyTorch and ONNX backends with the same two-input model interface."""

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.models.bi_encoder import BiEncoder
from src.models.cross_encoder import CrossEncoder
from src.train.wp2_common import restore_checkpoint


M2 = "m2_biencoder_base"
M3 = "m3_biencoder_hnm"
M4B = "m4_crossencoder_rdrop"
ONNX_FILES = {M3: "bi_encoder.onnx", M4B: "cross_encoder.onnx"}
CPU_THREADS = 4


def pair_segment_ids(ids, mask, sep_token_id):
    # The first [SEP] belongs to segment A. Segment B starts after it.
    separators = ids.eq(sep_token_id).to(torch.long)
    return ((separators.cumsum(dim=-1) - separators) > 0).to(torch.long) * mask


class TwoInputEncoder(nn.Module):
    def __init__(self, model, sep_token_id=None):
        super().__init__()
        self.model = model
        self.sep_token_id = sep_token_id

    def forward(self, input_ids, attention_mask):
        segment_ids = None
        if self.sep_token_id is not None:
            segment_ids = pair_segment_ids(input_ids, attention_mask, self.sep_token_id)
        return self.model(input_ids, attention_mask, token_type_ids=segment_ids)


def load_torch_encoder(checkpoints, name, device):
    cross = name == M4B
    model, tokenizer, metadata = restore_checkpoint(
        checkpoints / name, CrossEncoder if cross else BiEncoder, device=device, fp16=False,
    )
    if device.type == "cuda":
        model.half()
    wrapper = TwoInputEncoder(model, tokenizer.sep_token_id if cross else None).eval()
    return wrapper, tokenizer, metadata


def ort_session(path: Path, threads=CPU_THREADS):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@dataclass
class EncoderBackend:
    tokenizer: object
    max_length: int
    num_params: int
    device: torch.device
    model: object
    is_onnx: bool = False
    _tokenizer_lock: object = field(default_factory=Lock, init=False, repr=False)

    def tokens(self, left, right=None):
        # Fast tokenizers switch padding and truncation options while encoding.
        with self._tokenizer_lock:
            return self.tokenizer(
                left, text_pair=right, truncation=True, max_length=self.max_length,
                padding=True, return_tensors="np" if self.is_onnx else "pt",
                return_token_type_ids=False, split_special_tokens=True,
            )

    @torch.inference_mode()
    def __call__(self, left, right=None):
        tokens = self.tokens(left, right)
        if self.is_onnx:
            output = self.model.run(None, dict(tokens))[0]
        else:
            output = self.model(**tokens.to(self.device)).float().cpu().numpy()
        return np.asarray(output, dtype=np.float32)

