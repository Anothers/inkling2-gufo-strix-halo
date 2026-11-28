#!/usr/bin/env python3
"""Convert incoai/Inkling-2-Mini-DFlash2 safetensors to GGUF v3 (Q8_0, Q4_Q8, Q4_0)."""

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def load_safetensors_bf16(st_path: Path):
    with open(st_path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size).decode("utf-8"))
        data_base = 8 + header_size
        raw_buf = np.memmap(st_path, dtype=np.uint8, mode="r", offset=data_base)
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        assert dtype == "BF16", f"Unexpected dtype {dtype} for {name}"
        u16_arr = np.frombuffer(raw_buf[start:end], dtype=np.uint16).reshape(shape)
        tensors[name] = u16_arr
    return tensors


def bf16_u16_to_f32_torch(u16_arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t_u16 = torch.from_numpy(np.array(u16_arr, copy=True)).to(device=device)
    t_b16 = t_u16.view(torch.bfloat16)
    return t_b16.float()


def quantize_q8_0_gpu(f32_2d: torch.Tensor) -> bytes:
    rows, cols = f32_2d.shape
    assert cols % 32 == 0
    blocks = f32_2d.reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    scale_f32 = amax / 127.0
    scale_f16 = scale_f32.to(torch.float16)
    # Re-read exact fp16 scale for symmetric rounding parity
    eff_scale = scale_f16.float()
    inv_scale = torch.where(eff_scale > 0.0, 1.0 / eff_scale, torch.zeros_like(eff_scale))
    qs = torch.clamp(torch.round(blocks * inv_scale), -127.0, 127.0).to(torch.int8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, 0:2] = scale_f16.cpu().numpy().view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:34] = qs.cpu().numpy().view(np.uint8).reshape(n_blocks, 32)
    return out.tobytes()


def quantize_q4_0_gpu(f32_2d: torch.Tensor) -> bytes:
    rows, cols = f32_2d.shape
    assert cols % 32 == 0
    blocks = f32_2d.reshape(-1, 32)
    # Standard ggml quantize_row_q4_0_ref: max_abs_signed / -8.0 or absmax / 7.5?
    # Let us match ggml quantize_row_q4_0_ref exactly:
    # find idx with max abs(v); d = max_val / -8.0f -> wait: in ggml, d can be negative?
    # Wait: check Q4_0 scale sign! Standard symmetric unsigned [0..15] - 8 -> [-8..7]:
    # Optimal least-squares / min-max positive scale: d = max(max_v / 7.0, -min_v / 8.0)
    max_v = blocks.amax(dim=1, keepdim=True)
    min_v = blocks.amin(dim=1, keepdim=True)
    scale_f32 = torch.maximum(max_v / 7.0, -min_v / 8.0)
    scale_f16 = scale_f32.to(torch.float16)
    eff_scale = scale_f16.float()
    inv_scale = torch.where(eff_scale > 0.0, 1.0 / eff_scale, torch.zeros_like(eff_scale))
    q = torch.clamp(torch.round(blocks * inv_scale) + 8.0, 0.0, 15.0).to(torch.uint8)
    # GGML Q4_0 layout: low nibble = elements 0..15, high nibble = elements 16..31!
    packed = (q[:, 0:16] & 0x0F) | ((q[:, 16:32] & 0x0F) << 4)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, 0:2] = scale_f16.cpu().numpy().view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:18] = packed.cpu().numpy()
    return out.tobytes()


class GgufWriterSimple:
    def __init__(self):
        self.kv_list = []
        self.tensor_list = []

    def add_string(self, key: str, val: str):
        self.kv_list.append((key, GGUF_TYPE_STRING, val))

    def add_uint32(self, key: str, val: int):
        self.kv_list.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_float32(self, key: str, val: float):
        self.kv_list.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool):
        self.kv_list.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_array(self, key: str, elem_type: int, vals: list):
        self.kv_list.append((key, GGUF_TYPE_ARRAY, (elem_type, vals)))

    def add_tensor(self, name: str, ggml_dims: list, ggml_type: int, raw_bytes: bytes):
        self.tensor_list.append((name, ggml_dims, ggml_type, raw_bytes))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_val(self, vtype: int, val) -> bytes:
        if vtype == GGUF_TYPE_UINT32:
            return struct.pack("<I", val)
        if vtype == GGUF_TYPE_FLOAT32:
            return struct.pack("<f", val)
        if vtype == GGUF_TYPE_BOOL:
            return struct.pack("<?", val)
        if vtype == GGUF_TYPE_STRING:
            return self._pack_str(val)
        if vtype == GGUF_TYPE_ARRAY:
            etype, items = val
            out = bytearray(struct.pack("<IQ", etype, len(items)))
            for it in items:
                out.extend(self._pack_val(etype, it))
            return bytes(out)
        raise ValueError(f"Unsupported vtype {vtype}")

    def write(self, out_path: Path):
        header_buf = bytearray()
        header_buf.extend(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensor_list), len(self.kv_list)))
        for k, vt, v in self.kv_list:
            header_buf.extend(self._pack_str(k))
            header_buf.extend(struct.pack("<I", vt))
            header_buf.extend(self._pack_val(vt, v))

        offset = 0
        tensor_offsets = []
        for name, dims, gtype, raw_bytes in self.tensor_list:
            offset = (offset + GGUF_DEFAULT_ALIGNMENT - 1) // GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT
            tensor_offsets.append(offset)
            header_buf.extend(self._pack_str(name))
            header_buf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                header_buf.extend(struct.pack("<Q", d))
            header_buf.extend(struct.pack("<IQ", gtype, offset))
            offset += len(raw_bytes)

        pad_hdr = (-len(header_buf)) % GGUF_DEFAULT_ALIGNMENT
        if pad_hdr:
            header_buf.extend(b"\x00" * pad_hdr)

        with open(out_path, "wb") as f:
            f.write(header_buf)
            cur = 0
            for (_, _, _, raw_bytes), want_off in zip(self.tensor_list, tensor_offsets):
                if want_off > cur:
                    f.write(b"\x00" * (want_off - cur))
                    cur = want_off
                f.write(raw_bytes)
                cur += len(raw_bytes)


def build_variant(cfg: dict, st_tensors: dict, mode: str, out_path: Path, device: torch.device):
    t0 = time.time()
    dfc = cfg["dflash_config"]
    w = GgufWriterSimple()

    file_type_map = {"q8_0": 7, "q4_q8": 7, "q4_0": 2, "bf16": 32}
    w.add_string("general.architecture", "dflash")
    w.add_string("general.type", "model")
    w.add_string("general.name", f"Inkling 2 Mini DFlash2 ({mode})")
    w.add_uint32("general.file_type", file_type_map[mode])
    w.add_uint32("general.quantization_version", 2)

    w.add_uint32("dflash.block_count", cfg["num_hidden_layers"])
    w.add_uint32("dflash.context_length", 262144)
    w.add_uint32("dflash.embedding_length", cfg["hidden_size"])
    w.add_uint32("dflash.feed_forward_length", cfg["intermediate_size"])
    w.add_uint32("dflash.attention.head_count", cfg["num_attention_heads"])
    w.add_uint32("dflash.attention.head_count_kv", cfg["num_key_value_heads"])
    w.add_uint32("dflash.attention.key_length", cfg["head_dim"])
    w.add_uint32("dflash.attention.value_length", cfg["head_dim"])
    w.add_bool("dflash.attention.causal", False)
    w.add_uint32("dflash.attention.sliding_window", cfg["sliding_window"])
    w.add_array("dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, [True] * cfg["num_hidden_layers"])
    w.add_float32("dflash.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    w.add_float32("dflash.rope.freq_base", cfg["rope_parameters"]["rope_theta"])
    w.add_uint32("dflash.rope.dimension_count", cfg["head_dim"])
    w.add_array("dflash.rope.dimension_sections", GGUF_TYPE_UINT32, [cfg["head_dim"] // 2, 0, 0, 0])

    w.add_uint32("dflash.block_size", dfc["block_size"])
    w.add_uint32("dflash.conv_kernel_size", dfc["conv_kernel_size"])
    w.add_uint32("dflash.conv_group_size", dfc["conv_group_size"])
    w.add_uint32("dflash.selector_rank", dfc["selector_rank"])
    w.add_uint32("dflash.selector_top_k", dfc["selector_top_k"])
    w.add_float32("dflash.final_logit_softcapping", float(dfc["final_logit_softcapping"]))
    w.add_string("dflash.selector_softcap_mode", str(dfc["selector_softcap_mode"]))
    w.add_uint32("dflash.valid_vocab_size", 200064)
    w.add_array("dflash.target_layers", GGUF_TYPE_UINT32, [int(x) for x in dfc["target_layer_ids"]])
    w.add_uint32("tokenizer.ggml.mask_token_id", int(dfc["mask_token_id"]))

    def add_f32_vec(hf_name: str, gguf_name: str):
        arr_u16 = st_tensors[hf_name]
        f32 = bf16_u16_to_f32_torch(arr_u16, device).cpu().numpy().astype(np.float32)
        ggml_dims = list(reversed(arr_u16.shape))
        w.add_tensor(gguf_name, ggml_dims, GGML_TYPE_F32, f32.tobytes())

    def add_bf16_mat(hf_name: str, gguf_name: str):
        arr_u16 = np.ascontiguousarray(st_tensors[hf_name])
        ggml_dims = list(reversed(arr_u16.shape))
        w.add_tensor(gguf_name, ggml_dims, GGML_TYPE_BF16, arr_u16.tobytes())

    def add_quant_mat(hf_name: str, gguf_name: str, qtype: str):
        arr_u16 = st_tensors[hf_name]
        ggml_dims = list(reversed(arr_u16.shape))
        if qtype == "bf16":
            w.add_tensor(gguf_name, ggml_dims, GGML_TYPE_BF16, np.ascontiguousarray(arr_u16).tobytes())
            return
        f32 = bf16_u16_to_f32_torch(arr_u16, device)
        if qtype == "q8_0":
            raw = quantize_q8_0_gpu(f32)
            w.add_tensor(gguf_name, ggml_dims, GGML_TYPE_Q8_0, raw)
        elif qtype == "q4_0":
            raw = quantize_q4_0_gpu(f32)
            w.add_tensor(gguf_name, ggml_dims, GGML_TYPE_Q4_0, raw)
        else:
            raise ValueError(qtype)

    # Global tensors
    add_f32_vec("hidden_norm.weight", "enc.output_norm.weight")
    fc_q = "bf16" if mode == "bf16" else ("q4_0" if mode == "q4_0" else "q8_0")
    add_quant_mat("fc.weight", "fc.weight", fc_q)
    add_f32_vec("norm.weight", "output_norm.weight")
    sel_h_q = "bf16" if mode == "bf16" else "q8_0"
    add_quant_mat("candidate_selector.hidden_projection.weight", "selector_hidden.weight", sel_h_q)
    add_bf16_mat("candidate_selector.predecessor_codebook", "selector_predecessor.weight")
    add_bf16_mat("candidate_selector.successor_codebook", "selector_successor.weight")

    # 5 Decoder layers
    for i in range(cfg["num_hidden_layers"]):
        hp = f"layers.{i}." if f"layers.{i}.input_layernorm.weight" in st_tensors else f"model.layers.{i}."
        gp = f"blk.{i}."
        attn_q = "bf16" if mode == "bf16" else ("q4_0" if mode == "q4_0" else "q8_0")
        ffn_q = "bf16" if mode == "bf16" else ("q4_0" if mode in ("q4_0", "q4_q8") else "q8_0")
        conv_q = "bf16" if mode == "bf16" else "q8_0"

        add_f32_vec(hp + "input_layernorm.weight", gp + "attn_norm.weight")
        add_f32_vec(hp + "attention_conv.base_kernel", gp + "attn_conv_base")
        add_quant_mat(hp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj.weight", conv_q)
        add_quant_mat(hp + "self_attn.q_proj.weight", gp + "attn_q.weight", attn_q)
        add_quant_mat(hp + "self_attn.k_proj.weight", gp + "attn_k.weight", attn_q)
        add_quant_mat(hp + "self_attn.v_proj.weight", gp + "attn_v.weight", attn_q)
        add_f32_vec(hp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight")
        add_f32_vec(hp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight")
        add_quant_mat(hp + "self_attn.o_proj.weight", gp + "attn_output.weight", attn_q)

        add_f32_vec(hp + "post_attention_layernorm.weight", gp + "ffn_norm.weight")
        add_f32_vec(hp + "mlp_conv.base_kernel", gp + "ffn_conv_base")
        add_quant_mat(hp + "mlp_conv.kernel_projection.weight", gp + "ffn_conv_proj.weight", conv_q)
        add_quant_mat(hp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", ffn_q)
        add_quant_mat(hp + "mlp.up_proj.weight", gp + "ffn_up.weight", ffn_q)
        add_quant_mat(hp + "mlp.down_proj.weight", gp + "ffn_down.weight", ffn_q)

    w.write(out_path)
    dt = time.time() - t0
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Wrote {out_path} ({sz_mb:.2f} MiB, {len(w.tensor_list)} tensors) in {dt:.2f}s")


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Convert incoai/Inkling-2-Mini-DFlash2 safetensors to GGUF v3 (default: q8_0)."
    )
    parser.add_argument("--hf-dir", type=Path, required=True, help="Directory containing config.json and model.safetensors")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for converted GGUF file(s)")
    parser.add_argument("--modes", type=str, default="q8_0", help="Comma-separated quantization modes: q8_0,q4_q8,q4_0,bf16")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for quantization (default: cpu)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.hf_dir / "config.json").read_text())
    st_tensors = load_safetensors_bf16(args.hf_dir / "model.safetensors")
    print(f"Loaded {len(st_tensors)} BF16 tensors from safetensors")
    device = torch.device(args.device)
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        build_variant(cfg, st_tensors, mode, args.out_dir / f"dflash2_inkling2_mini_{mode}.gguf", device)


if __name__ == "__main__":
    main()
