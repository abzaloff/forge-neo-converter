import json
import os
import queue
import re
import struct
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import safetensors
import safetensors.torch
import torch

try:
    import comfy_kitchen as ck
    from comfy_kitchen.registry import registry as ck_registry
    from comfy_kitchen.tensor import (
        TensorCoreConvRotW4A4Layout,
        TensorCoreMXFP8Layout,
        TensorCoreNVFP4Layout,
        TensorWiseINT8Layout,
    )
except ImportError:
    ck = None
    ck_registry = None
    TensorCoreMXFP8Layout = None
    TensorCoreNVFP4Layout = None
    TensorWiseINT8Layout = None
    TensorCoreConvRotW4A4Layout = None

try:
    from comfy_kitchen.tensor import AsymW4A8Int8Layout
except ImportError:
    AsymW4A8Int8Layout = None

try:
    from comfy_kitchen.tensor import TensorCoreAWQW4A16Layout
except ImportError:
    TensorCoreAWQW4A16Layout = None

try:
    from comfy_kitchen.tensor import TensorCoreSVDQuantW4A4Layout
except ImportError:
    TensorCoreSVDQuantW4A4Layout = None


ANY_QUANT_INPUT_SUPPORTED = True
STREAMING_PIPELINE_ENABLED = True
AUTO_DETECT_PROFILE = "Auto (Detect)"
EXTENSION_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_JSON = os.path.join(EXTENSION_DIR, "models.json")

PREFETCH_QUEUE_SIZE = 3
WRITER_QUEUE_SIZE = 4
STREAM_WRITE_BUFFER_BYTES = 4 * 1024 * 1024
HEADER_REPACK_CHUNK_BYTES = 16 * 1024 * 1024
CUDA_MIN_FREE_VRAM_BYTES = int(1.5 * 1024 ** 3)
CUDA_MIN_FREE_VRAM_RATIO = 0.15

EXTENDED_METADATA_KEYS = ["config", "license", "encrypted_wandb_properties"]
TARGET_FORMATS = ["nvfp4", "fp8", "mxfp8", "int8", "int8_convrot", "int4_convrot", "w4a8_convrot", "w6a8_convrot", "fp16", "fp32"]
TEXT_ENCODER_PROFILE = "Text-Encoder"
CONVROT_GROUPSIZE = 256
CONVROT_GROUPSIZES = (256, 64, 16)
INT4_QUANT_GROUPSIZE = 64
W4A8_QUANT_GROUPSIZE = 16
# FNC_W6A8_EXPERIMENT_V1
W6A8_QUANT_GROUPSIZE = 32
W6A8_MIN_OUT_FEATURES = 64
FORGE_SENSITIVE_SUBSTRINGS = (
    "embed",
    "bias",
    "norm",
    "scale",
    "llm",
    "first_stage_model",
    "cond_stage_model",
    "vae",
    "text",
    "time",
)

PRECISION_RE = re.compile(
    r"[-_.](fp32|fp16|bf16|mxfp8|fp8(?:_e[45]m[23](?:fn)?)?(?:_scaled)?(?:_fast)?|int[48](?:_convrot)?|w4a[48]_convrot|w6a8_convrot|nvfp4)(?=[-_.]|$)",
    re.IGNORECASE,
)

FP8_DTYPES = tuple(dtype for dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dtype is not None)
FLOAT8_E8M0 = getattr(torch, "float8_e8m0fnu", None)

SAFETENSORS_DTYPE_TO_TORCH = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _st_code, _torch_attr in (
    ("U16", "uint16"),
    ("U32", "uint32"),
    ("U64", "uint64"),
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"),
):
    _dt = getattr(torch, _torch_attr, None)
    if _dt is not None:
        SAFETENSORS_DTYPE_TO_TORCH[_st_code] = _dt
TORCH_DTYPE_TO_SAFETENSORS = {v: k for k, v in SAFETENSORS_DTYPE_TO_TORCH.items()}

DTYPE_NAMES = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.int8: "int8",
    torch.uint8: "uint8",
}

if hasattr(torch, "float8_e4m3fn"):
    DTYPE_NAMES[torch.float8_e4m3fn] = "fp8_e4m3fn"
if hasattr(torch, "float8_e5m2"):
    DTYPE_NAMES[torch.float8_e5m2] = "fp8_e5m2"


@dataclass
class StreamingInputPlan:
    keys: list
    metadata: dict
    input_format: str
    dtypes: dict
    scale_by_weight: dict
    skipped_keys: set
    dequant_specs: dict = field(default_factory=dict)


def _noop_logger(_message):
    pass


def load_model_configs():
    with open(MODELS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def model_types():
    return list(load_model_configs()["models"].keys())


def detect_model_profile(keys):
    """Infer the models.json architecture profile from checkpoint tensor keys."""
    key_set = set(keys)

    def has_suffix(suffix):
        return any(k == suffix or k.endswith("." + suffix) for k in key_set)

    def has_substring(sub):
        return any(sub in k for k in key_set)

    if has_suffix("txtfusion.projector.weight") or (
        has_suffix("first.weight") and has_suffix("last.linear.weight") and has_substring("txtfusion.")
    ):
        return "Krea-2"
    if has_suffix("shared_block_modulation.weight") and has_substring("ffn_up_gate.weight"):
        return "MOSS"
    if has_suffix("adaln_t_table") or (
        has_substring("token_refiner.") and has_suffix("attn.qkv_proj.weight")
    ):
        return "MiniMax H3"
    if has_suffix("cap_embedder.1.weight") and has_substring("noise_refiner."):
        return "Z-Image"
    if has_suffix("head.modulation") and has_suffix("patch_embedding.weight"):
        return "Wan (All Versions)"
    if has_substring("distilled_guidance_layer."):
        return "Chroma"
    if has_substring("double_blocks.0.") and has_suffix("img_in.weight"):
        return "Flux1 / Flux2"
    if has_substring("llm_adapter.blocks.0."):
        return "Anima"
    if (
        (has_suffix("txt_in.text_norm.weight") and has_suffix("modulation.1.weight"))
        or (has_suffix("txt_norm.weight") and has_suffix("img_in.weight"))
    ):
        return "Qwen-Image"
    if has_substring("attn.proj_qkv_vid"):
        return "SeedVR (All Versions)"
    if has_substring("adaln_single.") or has_substring("vocoder."):
        return "LTX-Video (All Versions)"
    if has_suffix("input_blocks.0.0.weight"):
        return "SDXL (Not NVFP4)"
    return None


def get_profile(configs, model_type, target_format=None):
    default = configs["default"]
    profile = configs["models"].get(model_type, default)
    blacklist = list(profile.get("blacklist", default["blacklist"]))
    override = {}
    if target_format:
        override = profile.get("target_overrides", {}).get(target_format, {})
        remove = set(override.get("blacklist_remove", []))
        if remove:
            blacklist = [name for name in blacklist if name not in remove]
        for name in override.get("blacklist_add", []):
            if name not in blacklist:
                blacklist.append(name)
    return (
        blacklist,
        profile.get("fp8_layers", default["fp8_layers"]),
        profile.get("preserve_extended_metadata", default["preserve_extended_metadata"]),
        override,
    )


def build_output_path(out_dir, base_name, target_format):
    stem = PRECISION_RE.sub("", base_name).rstrip("-_.")
    return os.path.join(out_dir, f"{stem}-{target_format}.safetensors")


def format_size(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def encode_quant_config(info):
    return torch.tensor(list(json.dumps(info).encode("utf-8")), dtype=torch.uint8)


def keep_tensor_dtype(tensor):
    if tensor.dtype in (torch.float32, torch.bfloat16):
        return tensor.to(dtype=torch.float16)
    return tensor


def preserve_tensor(tensor, source_kind, preserve_source_dtype=False):
    if preserve_source_dtype:
        return tensor, "kept"
    if source_kind == "text_encoder" and tensor.dtype.is_floating_point:
        return tensor.to(dtype=torch.bfloat16), "kept bf16"
    return keep_tensor_dtype(tensor), "kept"


def is_quantizable_weight(key, tensor, protected_substrings=FORGE_SENSITIVE_SUBSTRINGS):
    if not key.endswith(".weight"):
        return False
    if any(name in key for name in protected_substrings):
        return False
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    return tensor.ndim == 2


def can_quantize_weight(key, tensor, protected_substrings=FORGE_SENSITIVE_SUBSTRINGS, alignment=16):
    if not is_quantizable_weight(key, tensor, protected_substrings=protected_substrings):
        return False
    return tensor.size(0) % alignment == 0 and tensor.size(1) % alignment == 0


def best_convrot_groupsize(in_features):
    """Pick the largest supported Hadamard group that divides K (in_features)."""
    return next((group for group in CONVROT_GROUPSIZES if in_features % group == 0), None)


def tensor_nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def detect_input_format(sd, metadata):
    counts = Counter(DTYPE_NAMES.get(v.dtype, str(v.dtype)) for v in sd.values())
    parts = [f"{name} ({n} tensors)" for name, n in counts.most_common()]
    fmt = ", ".join(parts)
    if "scaled_fp8" in sd:
        fmt += " [ComfyUI scaled fp8]"
    elif metadata and "_quantization_metadata" in metadata:
        fmt += " [quantization metadata]"
    return fmt


def load_input(path, log=_noop_logger):
    log(f"Loading: {path}")
    sd = safetensors.torch.load_file(path)
    with safetensors.safe_open(path, framework="pt") as f:
        orig_meta = f.metadata()
    return sd, orig_meta


def _parse_embedded_quant_config(tensor):
    return json.loads(bytes(tensor.cpu().to(torch.uint8).tolist()))


_HADAMARD_CACHE = {}


def _build_hadamard_fallback(size, device, dtype=torch.float32):
    cache_key = (int(size), str(device), dtype)
    cached = _HADAMARD_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0:
        raise ValueError(f"ConvRot Hadamard group size must be a power of 4 >= 4, got {size}")
    h4 = torch.tensor(
        [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    if cur != size:
        raise ValueError(f"ConvRot Hadamard group size must be a power of 4, got {size}")
    h_norm = h / (size ** 0.5)
    _HADAMARD_CACHE[cache_key] = h_norm
    return h_norm


def _fallback_dequantize_int8_convrot(qdata, scale, group_size, out_dtype=torch.bfloat16):
    w_rot = qdata.to(torch.float32) * scale.to(torch.float32)
    orig_shape = w_rot.shape
    in_f = orig_shape[-1]
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by convrot_groupsize {group_size}")
    h = _build_hadamard_fallback(group_size, device=qdata.device, dtype=torch.float32)
    w_grouped = w_rot.reshape(-1, in_f // group_size, group_size)
    return torch.matmul(w_grouped, h.T).reshape(orig_shape).to(out_dtype)


def _extract_orig_shape(info, params_conf, default_rows, default_cols, bias_shape=None):
    raw_shape = (
        info.get("orig_shape")
        or params_conf.get("orig_shape")
        or info.get("shape")
        or params_conf.get("shape")
    )
    if raw_shape and len(raw_shape) == 2:
        return (int(raw_shape[0]), int(raw_shape[1]))
    rows = int(default_rows)
    if bias_shape and len(bias_shape) == 1 and 0 < int(bias_shape[0]) <= rows:
        rows = int(bias_shape[0])
    return (rows, int(default_cols))


def _collect_quant_layers(dtypes, metadata, embedded_quant_layers):
    quant_layers = {}
    if metadata and "_quantization_metadata" in metadata:
        raw_layers = json.loads(metadata["_quantization_metadata"]).get("layers", {})
        for raw_layer, info in raw_layers.items():
            layer = raw_layer[:-len(".weight")] if raw_layer.endswith(".weight") and raw_layer in dtypes else raw_layer
            if isinstance(info, dict):
                quant_layers[layer] = dict(info)

    for layer, info in embedded_quant_layers.items():
        if not isinstance(info, dict):
            continue
        if layer in quant_layers:
            merged = dict(info)
            merged.update(quant_layers[layer])
            quant_layers[layer] = merged
        else:
            quant_layers[layer] = dict(info)

    # Auto-detect unannotated structured quantization layouts from auxiliary keys.
    for key, dtype in dtypes.items():
        if not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        if layer in quant_layers:
            continue
        if f"{layer}.weight_s_rel" in dtypes and f"{layer}.weight_s_channel" in dtypes:
            quant_layers[layer] = {"format": "asym_w4a8_int8", "_auto_detected": True}
        elif dtype == torch.uint8 and f"{layer}.weight_scale" in dtypes and f"{layer}.weight_scale_2" in dtypes:
            quant_layers[layer] = {"format": "nvfp4"}
        elif (
            f"{layer}.weight_proj_down" in dtypes
            and f"{layer}.weight_proj_up" in dtypes
            and f"{layer}.weight_smooth_factor" in dtypes
        ):
            quant_layers[layer] = {"format": "svdquant_w4a4"}
        elif dtype == torch.int8 and f"{layer}.weight_zeros" in dtypes and f"{layer}.weight_scale" in dtypes:
            quant_layers[layer] = {"format": "awq_w4a16"}

    return quant_layers


_W4A8_FAMILY_LAYOUTS = (
    (4, W4A8_QUANT_GROUPSIZE),
    (6, W6A8_QUANT_GROUPSIZE),
    (6, 16),
)


def _resolve_w4a8_family_geometry(
    layer,
    fmt,
    info,
    params_conf,
    w_shape,
    s_rel_shape,
    has_codebook,
    convrot_gs,
):
    """Infer or validate (bits, group_size, k) from W4A8/W6A8 packed storage shapes."""
    if len(w_shape) != 2 or len(s_rel_shape) != 2:
        raise ValueError(
            f"{layer}: invalid W4A8/W6A8 tensor shapes weight={tuple(w_shape)}, "
            f"s_rel={tuple(s_rel_shape)}."
        )
    n, packed_cols = int(w_shape[0]), int(w_shape[1])
    groups = int(s_rel_shape[1])
    if groups <= 0 or int(s_rel_shape[0]) != n:
        raise ValueError(
            f"{layer}: invalid W4A8/W6A8 tensor shapes weight={tuple(w_shape)}, "
            f"s_rel={tuple(s_rel_shape)}."
        )

    explicit_gs = info.get("group_size", params_conf.get("group_size"))
    if info.get("_auto_detected"):
        bits_hint = None
    elif fmt in ("w6a8_int8", "w6a8_convrot"):
        bits_hint = 6
    elif fmt in ("asym_w4a8_int8", "w4a8_convrot"):
        bits_hint = 4
    else:
        bits_hint = None

    if has_codebook:
        if bits_hint == 6:
            raise ValueError(
                f"{layer}: W6A8 checkpoint cannot have a codebook tensor ({layer}.weight_codebook)."
            )
        allowed_bits = (4,)
    elif bits_hint is not None:
        allowed_bits = (bits_hint,)
    else:
        allowed_bits = (4, 6)

    if explicit_gs is not None:
        gs = int(explicit_gs)
        k = groups * gs
        bits = (packed_cols * 8) // k if gs > 0 and k > 0 else 0
        if (
            gs < 4
            or bits not in allowed_bits
            or k * bits != packed_cols * 8
        ):
            raise ValueError(
                f"{layer}: packed weight width {packed_cols} does not match "
                f"group_size={gs} (K={k}) at 4 or 6 bits."
            )
    else:
        candidates = [
            (cand_bits, cand_gs, groups * cand_gs)
            for cand_bits, cand_gs in _W4A8_FAMILY_LAYOUTS
            if cand_bits in allowed_bits and groups * cand_gs * cand_bits == packed_cols * 8
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot determine W4A8/W6A8 layout for '{layer}' "
                f"(weight {tuple(w_shape)}, s_rel {tuple(s_rel_shape)}): "
                "no quantization metadata or comfy_quant marker and the packed shapes "
                "do not uniquely match W4A8 (group 16) or W6A8 (group 32/16). "
                "Re-export the checkpoint with metadata. No output written."
            )
        bits, gs, k = candidates[0]

    if k % 16 != 0 or k % convrot_gs != 0:
        raise ValueError(
            f"{layer}: inferred K={k} must be divisible by 16 and convrot_groupsize={convrot_gs}."
        )
    if bits == 6 and (gs % 16 != 0 or k % 32 != 0):
        raise ValueError(
            f"{layer}: 6-bit W6A8 storage requires group_size % 16 == 0 and K % 32 == 0, "
            f"got group_size={gs}, K={k}."
        )
    return bits, gs, k


def _build_dequant_plan(keys, dtypes, shapes, quant_layers):
    skipped_keys = {key for key in keys if key.endswith(".comfy_quant")}
    scale_by_weight = {}
    dequant_specs = {}

    if "scaled_fp8" in dtypes:
        skipped_keys.add("scaled_fp8")

    for aux_suffix in (".scale_input", ".input_scale", ".pre_quant_scale"):
        for key in keys:
            if key.endswith(aux_suffix):
                layer = key[: -len(aux_suffix)]
                if f"{layer}.weight" in dtypes or layer in quant_layers or "scaled_fp8" in dtypes:
                    skipped_keys.add(key)

    for layer, info in quant_layers.items():
        weight_key = f"{layer}.weight"
        if weight_key not in dtypes:
            continue

        fmt = info.get("format")
        params_conf = info.get("params") if isinstance(info.get("params"), dict) else {}
        bias_shape = shapes.get(f"{layer}.bias")
        w_shape = shapes[weight_key]

        if fmt in ("float8_e4m3fn", "float8_e5m2"):
            scale_key = None
            for candidate in (f"{layer}.weight_scale", f"{layer}.scale_weight"):
                if candidate in dtypes:
                    scale_key = candidate
                    skipped_keys.add(candidate)
                    scale_by_weight[weight_key] = candidate
                    break
            dequant_specs[weight_key] = {"kind": "fp8", "fmt": fmt, "scale_key": scale_key}

        elif fmt in ("int8_tensorwise", "int8", "int8_convrot"):
            scale_key = None
            for candidate in (f"{layer}.weight_scale", f"{layer}.scale_weight"):
                if candidate in dtypes:
                    scale_key = candidate
                    break
            if scale_key is None:
                raise ValueError(
                    f"int8 weight '{weight_key}' has no '{layer}.weight_scale' tensor, cannot dequantize."
                )
            skipped_keys.add(scale_key)
            scale_by_weight[weight_key] = scale_key
            convrot = fmt == "int8_convrot" or bool(
                info.get("convrot", params_conf.get("convrot", False))
            )
            convrot_gs = int(
                info.get("convrot_groupsize", params_conf.get("convrot_groupsize", CONVROT_GROUPSIZE))
            )
            dequant_specs[weight_key] = {
                "kind": "int8_convrot" if convrot else "int8",
                "scale_key": scale_key,
                "convrot_groupsize": convrot_gs,
            }

        elif fmt == "nvfp4":
            bs_key = f"{layer}.weight_scale"
            ts_key = f"{layer}.weight_scale_2"
            if bs_key not in dtypes or ts_key not in dtypes:
                raise ValueError(
                    f"NVFP4 layer '{layer}' is missing required scale tensors "
                    f"('{bs_key}', '{ts_key}'), cannot dequantize."
                )
            skipped_keys.update((bs_key, ts_key))
            orig_shape = _extract_orig_shape(
                info, params_conf, w_shape[0], w_shape[1] * 2, bias_shape=bias_shape
            )
            dequant_specs[weight_key] = {
                "kind": "nvfp4",
                "block_scale_key": bs_key,
                "tensor_scale_key": ts_key,
                "orig_shape": orig_shape,
            }

        elif fmt == "mxfp8":
            bs_key = f"{layer}.weight_scale"
            if bs_key not in dtypes:
                raise ValueError(
                    f"MXFP8 layer '{layer}' is missing required scale tensor '{bs_key}', cannot dequantize."
                )
            skipped_keys.add(bs_key)
            orig_shape = _extract_orig_shape(
                info, params_conf, w_shape[0], w_shape[1], bias_shape=bias_shape
            )
            dequant_specs[weight_key] = {
                "kind": "mxfp8",
                "block_scale_key": bs_key,
                "orig_shape": orig_shape,
            }

        elif fmt in ("convrot_w4a4", "int4_convrot", "w4a4_convrot"):
            scale_key = f"{layer}.weight_scale"
            if scale_key not in dtypes:
                raise ValueError(
                    f"ConvRot W4A4 layer '{layer}' is missing required scale tensor '{scale_key}', cannot dequantize."
                )
            skipped_keys.add(scale_key)
            convrot_gs = int(
                info.get("convrot_groupsize", params_conf.get("convrot_groupsize", CONVROT_GROUPSIZE))
            )
            quant_gs = int(
                info.get("quant_group_size", params_conf.get("quant_group_size", INT4_QUANT_GROUPSIZE))
            )
            orig_shape = _extract_orig_shape(
                info, params_conf, w_shape[0], w_shape[1] * 2, bias_shape=bias_shape
            )
            dequant_specs[weight_key] = {
                "kind": "convrot_w4a4",
                "scale_key": scale_key,
                "convrot_groupsize": convrot_gs,
                "quant_group_size": quant_gs,
                "orig_shape": orig_shape,
            }

        elif fmt in ("asym_w4a8_int8", "w6a8_int8", "w4a8_convrot", "w6a8_convrot"):
            s_rel_key = f"{layer}.weight_s_rel"
            s_channel_key = f"{layer}.weight_s_channel"
            if s_rel_key not in dtypes or s_channel_key not in dtypes:
                raise ValueError(
                    f"{fmt} layer '{layer}' is missing required scale tensors "
                    f"('{s_rel_key}', '{s_channel_key}'), cannot dequantize."
                )
            skipped_keys.update((s_rel_key, s_channel_key))
            corr_key = f"{layer}.weight_correction" if f"{layer}.weight_correction" in dtypes else None
            cb_key = f"{layer}.weight_codebook" if f"{layer}.weight_codebook" in dtypes else None
            extra_scale_key = f"{layer}.weight_scale" if f"{layer}.weight_scale" in dtypes else None
            for opt_key in (corr_key, cb_key, extra_scale_key):
                if opt_key is not None:
                    skipped_keys.add(opt_key)
            convrot_gs = int(
                info.get("convrot_groupsize", params_conf.get("convrot_groupsize", CONVROT_GROUPSIZE))
            )
            bits, group_size, k_cols = _resolve_w4a8_family_geometry(
                layer,
                fmt,
                info,
                params_conf,
                w_shape,
                shapes[s_rel_key],
                cb_key is not None,
                convrot_gs,
            )
            orig_shape = _extract_orig_shape(
                info, params_conf, w_shape[0], k_cols, bias_shape=bias_shape
            )
            dequant_specs[weight_key] = {
                "kind": "w4a8_int8",
                "s_rel_key": s_rel_key,
                "s_channel_key": s_channel_key,
                "correction_key": corr_key,
                "codebook_key": cb_key,
                "group_size": group_size,
                "convrot_groupsize": convrot_gs,
                "orig_shape": orig_shape,
                "bits": bits,
            }

        elif fmt == "awq_w4a16":
            scale_key = f"{layer}.weight_scale"
            zeros_key = f"{layer}.weight_zeros"
            if scale_key not in dtypes or zeros_key not in dtypes:
                raise ValueError(
                    f"AWQ W4A16 layer '{layer}' is missing required scale/zero tensors "
                    f"('{scale_key}', '{zeros_key}'), cannot dequantize."
                )
            skipped_keys.update((scale_key, zeros_key))
            orig_k = w_shape[1] * 2
            s_shape = shapes[scale_key]
            default_gs = orig_k // max(1, s_shape[0])
            group_size = int(info.get("group_size", params_conf.get("group_size", default_gs)))
            orig_shape = _extract_orig_shape(
                info, params_conf, w_shape[0], orig_k, bias_shape=bias_shape
            )
            dequant_specs[weight_key] = {
                "kind": "awq_w4a16",
                "scale_key": scale_key,
                "zeros_key": zeros_key,
                "group_size": group_size,
                "orig_shape": orig_shape,
            }

        elif fmt == "svdquant_w4a4":
            scale_key = f"{layer}.weight_scale"
            pd_key = f"{layer}.weight_proj_down"
            pu_key = f"{layer}.weight_proj_up"
            sf_key = f"{layer}.weight_smooth_factor"
            req = (scale_key, pd_key, pu_key, sf_key)
            if any(rk not in dtypes for rk in req):
                raise ValueError(
                    f"SVDQuant W4A4 layer '{layer}' is missing required tensors {req}, cannot dequantize."
                )
            skipped_keys.update(req)
            act_unsigned = bool(info.get("act_unsigned", params_conf.get("act_unsigned", False)))
            dequant_specs[weight_key] = {
                "kind": "svdquant_w4a4",
                "scale_key": scale_key,
                "proj_down_key": pd_key,
                "proj_up_key": pu_key,
                "smooth_factor_key": sf_key,
                "act_unsigned": act_unsigned,
            }

        else:
            raise ValueError(f"Unsupported quantization format '{fmt}' for layer '{layer}'.")

    # Handle ComfyUI scaled_fp8 and unannotated FP8 / INT8 weights.
    if "scaled_fp8" in dtypes:
        for scale_key in (key for key in keys if key.endswith(".scale_weight")):
            weight_key = scale_key[: -len(".scale_weight")] + ".weight"
            if weight_key in dtypes and weight_key not in dequant_specs:
                scale_by_weight[weight_key] = scale_key
                skipped_keys.add(scale_key)
                dequant_specs[weight_key] = {"kind": "fp8", "fmt": None, "scale_key": scale_key}

    for key, dtype in dtypes.items():
        if key in skipped_keys or key in dequant_specs or not key.endswith(".weight"):
            continue
        if dtype in FP8_DTYPES:
            scale_key = key + "_scale"
            if scale_key in dtypes:
                scale_by_weight[key] = scale_key
                skipped_keys.add(scale_key)
                dequant_specs[key] = {"kind": "fp8", "fmt": None, "scale_key": scale_key}
            else:
                dequant_specs[key] = {"kind": "fp8", "fmt": None, "scale_key": None}
        elif dtype == torch.int8:
            scale_key = key + "_scale"
            if scale_key in dtypes:
                scale_by_weight[key] = scale_key
                skipped_keys.add(scale_key)
                dequant_specs[key] = {"kind": "int8", "scale_key": scale_key}
            else:
                raise ValueError(
                    f"int8 weight '{key}' has no '{scale_key}' tensor, cannot dequantize."
                )

    return dequant_specs, scale_by_weight, skipped_keys


def _dequantize_weight_tensor(weight, spec, getter, device="cpu", keep_on_device=False):
    kind = spec["kind"]
    work_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    stay_on_device = bool(keep_on_device and work_device == "cuda")

    def _finish(tensor):
        bf16 = tensor.to(dtype=torch.bfloat16)
        return bf16 if stay_on_device else bf16.cpu()

    if kind == "fp8":
        w = weight.to(device=work_device)
        fmt = spec.get("fmt")
        if w.dtype == torch.uint8:
            fp8_dtype = getattr(torch, fmt, None) if fmt else getattr(torch, "float8_e4m3fn", None)
            if fp8_dtype is not None:
                w = w.view(fp8_dtype)
        scale_key = spec.get("scale_key")
        if scale_key is not None:
            scale = getter(scale_key).to(device=work_device, dtype=torch.float32)
            out = w.to(torch.float32) * scale
        else:
            out = w
        return _finish(out)

    if kind == "int8":
        w = weight.to(device=work_device, dtype=torch.float32)
        scale = getter(spec["scale_key"]).to(device=work_device, dtype=torch.float32)
        if scale.ndim == 1 and w.ndim >= 2 and scale.numel() == w.shape[0]:
            scale = scale.view(w.shape[0], *([1] * (w.ndim - 1)))
        return _finish(w * scale)

    if kind == "int8_convrot":
        q = weight.to(device=work_device, dtype=torch.int8).contiguous()
        scale = getter(spec["scale_key"]).to(device=work_device, dtype=torch.float32)
        group_size = int(spec["convrot_groupsize"])
        if scale.ndim == 1 and q.ndim >= 2 and scale.numel() == q.shape[0]:
            scale = scale.view(q.shape[0], *([1] * (q.ndim - 1)))
        if (
            TensorWiseINT8Layout is not None
            and hasattr(TensorWiseINT8Layout, "dequantize")
            and hasattr(TensorWiseINT8Layout, "Params")
        ):
            params = TensorWiseINT8Layout.Params(
                scale=scale,
                orig_dtype=torch.bfloat16,
                orig_shape=tuple(q.shape),
                is_weight=True,
                convrot=True,
                convrot_groupsize=group_size,
            )
            out = TensorWiseINT8Layout.dequantize(q, params)
        else:
            out = _fallback_dequantize_int8_convrot(q, scale, group_size, torch.bfloat16)
        return _finish(out)

    if kind == "nvfp4":
        if TensorCoreNVFP4Layout is None or not hasattr(TensorCoreNVFP4Layout, "dequantize"):
            raise RuntimeError("comfy-kitchen with TensorCoreNVFP4Layout is required to dequantize NVFP4 layers.")
        q = weight.to(device=work_device).view(torch.uint8).contiguous()
        bs = getter(spec["block_scale_key"]).to(device=work_device)
        if bs.dtype == torch.uint8:
            bs = bs.view(torch.float8_e4m3fn)
        ts = getter(spec["tensor_scale_key"]).to(device=work_device, dtype=torch.float32)
        orig_shape = tuple(spec["orig_shape"])
        params = TensorCoreNVFP4Layout.Params(
            scale=ts,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            block_scale=bs,
        )
        full = TensorCoreNVFP4Layout.dequantize(q, params)
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    if kind == "mxfp8":
        if TensorCoreMXFP8Layout is None or not hasattr(TensorCoreMXFP8Layout, "dequantize"):
            raise RuntimeError("comfy-kitchen with TensorCoreMXFP8Layout is required to dequantize MXFP8 layers.")
        q = weight.to(device=work_device)
        if q.dtype == torch.uint8:
            q = q.view(torch.float8_e4m3fn)
        q = q.contiguous()
        bs = getter(spec["block_scale_key"]).to(device=work_device)
        if FLOAT8_E8M0 is not None and bs.dtype != FLOAT8_E8M0:
            bs = bs.view(torch.uint8).view(FLOAT8_E8M0)
        orig_shape = tuple(spec["orig_shape"])
        params = TensorCoreMXFP8Layout.Params(
            scale=bs,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
        )
        try:
            full = TensorCoreMXFP8Layout.dequantize(q, params)
        except Exception:
            if ck_registry is None:
                raise
            full = None
            for backend in ("triton", "eager"):
                try:
                    with ck_registry.use_backend(backend):
                        full = TensorCoreMXFP8Layout.dequantize(q, params)
                    break
                except Exception:
                    continue
            if full is None:
                raise
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    if kind == "convrot_w4a4":
        if TensorCoreConvRotW4A4Layout is None or not hasattr(TensorCoreConvRotW4A4Layout, "dequantize"):
            raise RuntimeError(
                "comfy-kitchen with TensorCoreConvRotW4A4Layout is required to dequantize int4_convrot layers."
            )
        q = weight.to(device=work_device, dtype=torch.int8).contiguous()
        scale = getter(spec["scale_key"]).to(device=work_device, dtype=torch.float32).reshape(-1)
        orig_shape = tuple(spec["orig_shape"])
        params = TensorCoreConvRotW4A4Layout.Params(
            scale=scale,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            convrot_groupsize=int(spec["convrot_groupsize"]),
            quant_group_size=int(spec["quant_group_size"]),
        )
        full = TensorCoreConvRotW4A4Layout.dequantize(q, params)
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    if kind == "w4a8_int8":
        if AsymW4A8Int8Layout is None or not hasattr(AsymW4A8Int8Layout, "dequantize"):
            raise RuntimeError(
                "comfy-kitchen with AsymW4A8Int8Layout is required to dequantize w4a8_convrot layers."
            )
        q = weight.to(device=work_device, dtype=torch.int8).contiguous()
        s_rel = getter(spec["s_rel_key"]).to(device=work_device)
        if s_rel.dtype == torch.uint8:
            s_rel = s_rel.view(torch.float8_e4m3fn)
        s_channel = getter(spec["s_channel_key"]).to(device=work_device, dtype=torch.float32).reshape(-1)
        corr_key = spec.get("correction_key")
        cb_key = spec.get("codebook_key")
        correction = getter(corr_key).to(device=work_device) if corr_key else None
        codebook = getter(cb_key).to(device=work_device, dtype=torch.float32) if cb_key else None
        orig_shape = tuple(spec["orig_shape"])
        params = AsymW4A8Int8Layout.Params(
            scale=s_rel,
            s_channel=s_channel,
            correction=correction,
            codebook=codebook,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            group_size=int(spec["group_size"]),
            convrot_groupsize=int(spec["convrot_groupsize"]),
        )
        full = AsymW4A8Int8Layout.dequantize(q, params)
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    if kind == "awq_w4a16":
        if TensorCoreAWQW4A16Layout is None or not hasattr(TensorCoreAWQW4A16Layout, "dequantize"):
            raise RuntimeError(
                "comfy-kitchen with TensorCoreAWQW4A16Layout is required to dequantize awq_w4a16 layers."
            )
        q = weight.to(device=work_device, dtype=torch.int8).contiguous()
        scale = getter(spec["scale_key"]).to(device=work_device, dtype=torch.bfloat16)
        zeros = getter(spec["zeros_key"]).to(device=work_device, dtype=torch.bfloat16)
        orig_shape = tuple(spec["orig_shape"])
        params = TensorCoreAWQW4A16Layout.Params(
            scale=scale,
            zeros=zeros,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            group_size=int(spec["group_size"]),
        )
        full = TensorCoreAWQW4A16Layout.dequantize(q, params)
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    if kind == "svdquant_w4a4":
        if TensorCoreSVDQuantW4A4Layout is None or not hasattr(TensorCoreSVDQuantW4A4Layout, "dequantize"):
            raise RuntimeError(
                "comfy-kitchen with TensorCoreSVDQuantW4A4Layout is required to dequantize svdquant_w4a4 layers."
            )
        q = weight.to(device=work_device, dtype=torch.int8).contiguous()
        scale = getter(spec["scale_key"]).to(device=work_device, dtype=torch.bfloat16)
        proj_down = getter(spec["proj_down_key"]).to(device=work_device, dtype=torch.bfloat16)
        proj_up = getter(spec["proj_up_key"]).to(device=work_device, dtype=torch.bfloat16)
        smooth_factor = getter(spec["smooth_factor_key"]).to(device=work_device, dtype=torch.bfloat16)
        out_f = TensorCoreSVDQuantW4A4Layout.get_out_features_from_storage(q)
        in_f = int(smooth_factor.shape[0])
        orig_shape = (out_f, in_f)
        params = TensorCoreSVDQuantW4A4Layout.Params(
            scale=scale,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            proj_down=proj_down,
            proj_up=proj_up,
            smooth_factor=smooth_factor,
            act_unsigned=bool(spec.get("act_unsigned", False)),
        )
        full = TensorCoreSVDQuantW4A4Layout.dequantize(q, params)
        if tuple(full.shape) != orig_shape:
            full = full[: orig_shape[0], : orig_shape[1]]
        return _finish(full)

    raise ValueError(f"Unknown dequantization kind: {kind}")


def _describe_quant_formats(dequant_specs):
    kinds = sorted({spec["kind"] for spec in dequant_specs.values()})
    return ", ".join(kinds)


def _read_tensor_dtype_and_shape(handle, key):
    sl = handle.get_slice(key)
    dtype = SAFETENSORS_DTYPE_TO_TORCH.get(sl.get_dtype())
    if dtype is None:
        tensor = handle.get_tensor(key)
        return tensor.dtype, tuple(tensor.shape)
    return dtype, tuple(int(dim) for dim in sl.get_shape())


def inspect_streaming_input(path, log=_noop_logger):
    """Build a lightweight plan for reading and dequantizing one tensor at a time."""
    log(f"Inspecting input: {path}")
    counts = Counter()
    dtypes = {}
    shapes = {}
    embedded_quant_layers = {}

    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata()
        for key in keys:
            dtype, shape = _read_tensor_dtype_and_shape(handle, key)
            dtypes[key] = dtype
            shapes[key] = shape
            counts[DTYPE_NAMES.get(dtype, str(dtype))] += 1
            if key.endswith(".comfy_quant"):
                layer = key[: -len(".comfy_quant")]
                try:
                    embedded_quant_layers[layer] = _parse_embedded_quant_config(handle.get_tensor(key))
                except Exception:
                    log(f"Warning: could not parse embedded quant config for '{layer}', ignoring.")

    quant_layers = _collect_quant_layers(dtypes, metadata, embedded_quant_layers)
    dequant_specs, scale_by_weight, skipped_keys = _build_dequant_plan(
        keys, dtypes, shapes, quant_layers
    )

    parts = [f"{name} ({n} tensors)" for name, n in counts.most_common()]
    input_format = ", ".join(parts)
    if "scaled_fp8" in dtypes:
        input_format += " [ComfyUI scaled fp8]"
    elif quant_layers:
        desc = _describe_quant_formats(dequant_specs)
        input_format += f" [quantization metadata: {desc}]" if desc else " [quantization metadata]"
    elif metadata and "_quantization_metadata" in metadata:
        input_format += " [quantization metadata]"

    return StreamingInputPlan(
        keys=[key for key in keys if key not in skipped_keys],
        metadata=metadata,
        input_format=input_format,
        dtypes=dtypes,
        scale_by_weight=scale_by_weight,
        skipped_keys=skipped_keys,
        dequant_specs=dequant_specs,
    )


def _required_aux_keys_for_weight(key, plan):
    spec = (getattr(plan, "dequant_specs", None) or {}).get(key)
    if spec is not None:
        seen = []
        for field_name, aux_key in spec.items():
            if field_name.endswith("_key") and aux_key is not None and aux_key not in seen:
                seen.append(aux_key)
        return seen
    scale_key = (getattr(plan, "scale_by_weight", None) or {}).get(key)
    if scale_key is not None:
        return [scale_key]
    return ()


def _iter_prefetched_raw_inputs(path, plan, max_prefetch=PREFETCH_QUEUE_SIZE):
    prefetch_queue = queue.Queue(maxsize=max(1, int(max_prefetch)))
    stop_event = threading.Event()
    reader_error = [None]

    def _put_with_stop(item):
        while not stop_event.is_set():
            try:
                prefetch_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _reader_worker():
        try:
            with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
                for key in plan.keys:
                    if stop_event.is_set():
                        return
                    weight = handle.get_tensor(key)
                    aux_keys = _required_aux_keys_for_weight(key, plan)
                    aux = {ak: handle.get_tensor(ak) for ak in aux_keys} if aux_keys else None
                    if not _put_with_stop((key, weight, aux)):
                        return
        except BaseException as exc:
            reader_error[0] = exc
        finally:
            while not stop_event.is_set():
                try:
                    prefetch_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    reader_thread = threading.Thread(
        target=_reader_worker,
        name="forge-neo-converter-prefetch",
        daemon=True,
    )
    reader_thread.start()

    try:
        while True:
            item = prefetch_queue.get()
            if item is None:
                if reader_error[0] is not None:
                    raise reader_error[0]
                break
            yield item
    finally:
        stop_event.set()
        while True:
            try:
                prefetch_queue.get_nowait()
            except queue.Empty:
                break
        reader_thread.join()


def iter_streaming_input(path, plan, device="cpu", keep_on_device=False, prefetch=True):
    """Yield input tensors while dequantizing any quantized source layers to BF16."""
    dequant_specs = getattr(plan, "dequant_specs", None) or {}
    use_cuda = device == "cuda" and torch.cuda.is_available()
    stay_on_device = bool(keep_on_device and use_cuda)

    def _process_raw(key, tensor, getter):
        spec = dequant_specs.get(key)
        if spec is not None:
            if use_cuda:
                try:
                    return _dequantize_weight_tensor(
                        tensor, spec, getter, device="cuda", keep_on_device=stay_on_device
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    try:
                        return _dequantize_weight_tensor(
                            tensor, spec, getter, device="cuda", keep_on_device=stay_on_device
                        )
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        return _dequantize_weight_tensor(
                            tensor, spec, getter, device="cpu", keep_on_device=False
                        )
            return _dequantize_weight_tensor(
                tensor, spec, getter, device=device, keep_on_device=False
            )

        scale_key = plan.scale_by_weight.get(key)
        if scale_key is not None:
            work_device = "cuda" if stay_on_device else "cpu"
            scale = getter(scale_key).to(device=work_device, dtype=torch.float32)
            w_f32 = tensor.to(device=work_device, dtype=torch.float32)
            return (w_f32 * scale).to(torch.bfloat16)

        if tensor.dtype in FP8_DTYPES:
            if stay_on_device:
                return tensor.to(device="cuda", dtype=torch.bfloat16)
            return tensor.to(torch.bfloat16)

        return tensor

    if prefetch:
        for key, tensor, aux in _iter_prefetched_raw_inputs(path, plan):
            getter = aux.__getitem__ if aux is not None else (lambda _k: None)
            yield key, _process_raw(key, tensor, getter)
        return

    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        for key in plan.keys:
            tensor = handle.get_tensor(key)
            yield key, _process_raw(key, tensor, handle.get_tensor)


def _validate_saved_safetensors(path, tensors, metadata):
    if os.path.getsize(path) <= 0:
        raise RuntimeError("Saved safetensors file is empty.")

    expected_keys = set(tensors)
    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        saved_keys = set(handle.keys())
        if saved_keys != expected_keys:
            missing = sorted(expected_keys - saved_keys)
            extra = sorted(saved_keys - expected_keys)
            raise RuntimeError(
                f"Saved safetensors keys do not match output. Missing: {missing}; "
                f"extra: {extra}."
            )

        for key, expected in tensors.items():
            if isinstance(expected, tuple):
                expected_dtype, expected_shape = expected
            else:
                expected_dtype, expected_shape = expected.dtype, tuple(expected.shape)
            saved_dtype, saved_shape = _read_tensor_dtype_and_shape(handle, key)
            if saved_dtype != expected_dtype or saved_shape != expected_shape:
                raise RuntimeError(
                    f"Saved tensor '{key}' does not match output: expected "
                    f"{expected_dtype} {expected_shape}, got "
                    f"{saved_dtype} {saved_shape}."
                )

        saved_metadata = handle.metadata() or {}

    expected_metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
    if saved_metadata != expected_metadata:
        raise RuntimeError("Saved safetensors metadata does not match output metadata.")


def _maybe_release_vram(device):
    if device != "cuda" or not torch.cuda.is_available():
        return
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    min_free = max(CUDA_MIN_FREE_VRAM_BYTES, int(total_bytes * CUDA_MIN_FREE_VRAM_RATIO))
    if free_bytes < min_free and torch.cuda.memory_reserved() > torch.cuda.memory_allocated():
        torch.cuda.empty_cache()


def _tensor_to_raw_bytes(tensor):
    cpu = tensor.detach().cpu().contiguous()
    dtype_code = TORCH_DTYPE_TO_SAFETENSORS.get(cpu.dtype)
    if dtype_code is None:
        raise ValueError(f"Unsupported tensor dtype for safetensors streaming write: {cpu.dtype}")
    shape = tuple(int(dim) for dim in cpu.shape)
    if cpu.numel() == 0:
        return cpu.dtype, dtype_code, shape, b""
    raw_u8 = cpu.reshape(-1).view(torch.uint8).numpy()
    return cpu.dtype, dtype_code, shape, memoryview(raw_u8).cast("B")


class StreamingSafetensorsWriter:
    """Stream converted tensors directly to a partial safetensors file and commit atomically."""

    def __init__(
        self,
        output_path,
        expected_tensor_count=0,
        metadata_hint_bytes=0,
        reserved_header_len=None,
        max_queue_items=WRITER_QUEUE_SIZE,
        log=_noop_logger,
    ):
        self._output_path = os.path.abspath(output_path)
        self._log = log
        output_dir = os.path.dirname(self._output_path)
        output_name = os.path.basename(self._output_path)

        if reserved_header_len is None:
            raw_reserved = max(4096, int(expected_tensor_count) * 1024 + int(metadata_hint_bytes) + 4096)
        else:
            raw_reserved = max(8, int(reserved_header_len))
        self._reserved_header_len = ((raw_reserved + 7) // 8) * 8

        self._temp_path = None
        self._file = None
        self._header = OrderedDict()
        self._tensor_specs = {}
        self._data_offset = 0
        self._queue = queue.Queue(maxsize=max(1, int(max_queue_items)))
        self._abort_event = threading.Event()
        self._error = None
        self._finalized = False
        self._closed = False
        self._thread = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{output_name}.",
                suffix=".partial",
                delete=False,
            ) as temp_file:
                self._temp_path = temp_file.name

            self._log(f"Streaming temporary output: {self._temp_path}")
            self._file = open(self._temp_path, "w+b", buffering=STREAM_WRITE_BUFFER_BYTES)
            self._write_bytes(b"\x00" * (8 + self._reserved_header_len))
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="forge-neo-converter-writer",
                daemon=True,
            )
            self._thread.start()
        except BaseException:
            self.abort()
            raise

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        if not self._finalized:
            self.abort()

    def _write_bytes(self, data):
        self._file.write(data)

    def _write_tensor_locked(self, key, tensor):
        if key in self._header:
            raise ValueError(f"Duplicate output tensor key: {key}")
        dtype, dtype_code, shape, raw_bytes = _tensor_to_raw_bytes(tensor)
        start = self._data_offset
        if len(raw_bytes) > 0:
            self._write_bytes(raw_bytes)
        end = start + len(raw_bytes)
        self._header[key] = {
            "dtype": dtype_code,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
        self._tensor_specs[key] = (dtype, shape)
        self._data_offset = end

    def _writer_loop(self):
        try:
            while not self._abort_event.is_set():
                try:
                    batch = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if batch is None:
                    break
                for key, tensor in batch:
                    if self._abort_event.is_set():
                        return
                    self._write_tensor_locked(key, tensor)
        except BaseException as exc:
            self._error = exc
            self._abort_event.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def write_batch(self, items):
        if self._error is not None:
            raise self._error
        if self._finalized or self._closed:
            raise RuntimeError("Cannot write to a closed StreamingSafetensorsWriter.")
        if not items:
            return
        while True:
            if self._error is not None:
                raise self._error
            if self._abort_event.is_set():
                raise RuntimeError("StreamingSafetensorsWriter has been aborted.")
            try:
                self._queue.put(items, timeout=0.1)
                return
            except queue.Full:
                continue

    def _repack_with_exact_header(self, raw_header):
        exact_len = ((len(raw_header) + 7) // 8) * 8
        padded_header = raw_header + b" " * (exact_len - len(raw_header))
        output_dir = os.path.dirname(self._output_path)
        output_name = os.path.basename(self._output_path)
        old_temp = self._temp_path
        data_start = 8 + self._reserved_header_len
        repacked_path = None

        with tempfile.NamedTemporaryFile(
            dir=output_dir,
            prefix=f".{output_name}.repack.",
            suffix=".partial",
            delete=False,
        ) as temp_file:
            repacked_path = temp_file.name

        try:
            with (
                open(old_temp, "rb", buffering=STREAM_WRITE_BUFFER_BYTES) as src,
                open(repacked_path, "wb", buffering=STREAM_WRITE_BUFFER_BYTES) as dst,
            ):
                dst.write(struct.pack("<Q", len(padded_header)))
                dst.write(padded_header)
                src.seek(data_start)
                while True:
                    chunk = src.read(HEADER_REPACK_CHUNK_BYTES)
                    if not chunk:
                        break
                    dst.write(chunk)
                dst.flush()
            self._temp_path = repacked_path
            repacked_path = None
        finally:
            if repacked_path and os.path.exists(repacked_path):
                try:
                    os.remove(repacked_path)
                except OSError:
                    pass

        if old_temp and os.path.exists(old_temp):
            try:
                os.remove(old_temp)
            except OSError as error:
                self._log(f"Warning: could not remove temporary output '{old_temp}': {error}")

    def finalize(self, metadata):
        try:
            if self._error is not None:
                raise self._error
            while True:
                if self._error is not None:
                    raise self._error
                if self._abort_event.is_set():
                    raise RuntimeError("StreamingSafetensorsWriter has been aborted.")
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if self._thread is not None:
                self._thread.join()
                self._thread = None
            if self._error is not None:
                raise self._error

            header_doc = OrderedDict()
            clean_metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
            if clean_metadata:
                header_doc["__metadata__"] = clean_metadata
            header_doc.update(self._header)
            raw_header = json.dumps(header_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

            if len(raw_header) <= self._reserved_header_len:
                padded_header = raw_header + b" " * (self._reserved_header_len - len(raw_header))
                self._file.seek(0)
                self._write_bytes(struct.pack("<Q", len(padded_header)))
                self._write_bytes(padded_header)
                self._file.flush()
                self._file.close()
                self._file = None
            else:
                self._log(
                    f"Header size ({len(raw_header)} B) exceeded reserved slot "
                    f"({self._reserved_header_len} B); repacking header."
                )
                self._file.flush()
                self._file.close()
                self._file = None
                self._repack_with_exact_header(raw_header)

            _validate_saved_safetensors(self._temp_path, self._tensor_specs, clean_metadata)
            os.replace(self._temp_path, self._output_path)
            self._temp_path = None
            self._finalized = True
            self._closed = True
        finally:
            if not self._finalized:
                self.abort()

    def abort(self):
        self._abort_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
        if self._temp_path and os.path.exists(self._temp_path):
            try:
                os.remove(self._temp_path)
            except OSError as error:
                self._log(f"Warning: could not remove temporary output '{self._temp_path}': {error}")
        self._temp_path = None
        self._closed = True


def save_safetensors_atomic(tensors, output_path, metadata, log=_noop_logger):
    """Validate a same-directory temporary file before atomically replacing output."""
    output_dir = os.path.dirname(os.path.abspath(output_path))
    output_name = os.path.basename(output_path)
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir,
            prefix=f".{output_name}.",
            suffix=".partial",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name

        log(f"Writing temporary output: {temp_path}")
        safetensors.torch.save_file(tensors, temp_path, metadata=metadata)
        _validate_saved_safetensors(temp_path, tensors, metadata)
        os.replace(temp_path, output_path)
        temp_path = None
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as error:
                log(f"Warning: could not remove temporary output '{temp_path}': {error}")


def dequantize_input(sd, metadata, log=_noop_logger, device="cpu"):
    keys = list(sd.keys())
    dtypes = {k: v.dtype for k, v in sd.items()}
    shapes = {k: tuple(v.shape) for k, v in sd.items()}
    embedded_quant_layers = {}

    for k in [k for k in keys if k.endswith(".comfy_quant")]:
        layer = k[: -len(".comfy_quant")]
        try:
            embedded_quant_layers[layer] = _parse_embedded_quant_config(sd[k])
        except Exception:
            log(f"Warning: could not parse embedded quant config for '{layer}', ignoring.")

    quant_layers = _collect_quant_layers(dtypes, metadata, embedded_quant_layers)
    dequant_specs, _scale_by_weight, skipped_keys = _build_dequant_plan(
        keys, dtypes, shapes, quant_layers
    )

    for k, spec in dequant_specs.items():
        if k in sd:
            sd[k] = _dequantize_weight_tensor(sd[k], spec, sd.__getitem__, device=device)

    for k in skipped_keys:
        sd.pop(k, None)

    for k, v in list(sd.items()):
        if v.dtype in FP8_DTYPES:
            sd[k] = v.to(torch.bfloat16)

    return sd


def pick_mxfp8_backend(device, log=_noop_logger):
    probe = torch.randn(32, 32, device=device, dtype=torch.float32)
    try:
        TensorCoreMXFP8Layout.quantize(probe)
        return None
    except Exception as e:
        log(f"Warning: MXFP8 default backend failed ({e}). Trying fallback backends...")
    for backend in ("triton", "eager"):
        try:
            with ck_registry.use_backend(backend):
                TensorCoreMXFP8Layout.quantize(probe)
            log(f"MXFP8: using '{backend}' backend")
            return backend
        except Exception:
            continue
    raise RuntimeError("MXFP8 quantization is not supported by any comfy_kitchen backend in this environment. Try updating comfy-kitchen and PyTorch.")


def _require_quantization_deps(target_format):
    if target_format in ("fp16", "fp32"):
        return
    if ck is None:
        raise RuntimeError("comfy-kitchen is not installed. Install extension requirements before using quantized target formats.")
    if target_format == "int4_convrot" and TensorCoreConvRotW4A4Layout is None:
        raise RuntimeError("This comfy-kitchen version does not support int4_convrot. Update Forge Neo/comfy-kitchen first.")
    if target_format in ("w4a8_convrot", "w6a8_convrot") and AsymW4A8Int8Layout is None:
        raise RuntimeError(f"This comfy-kitchen version does not support {target_format}. Update Forge Neo/comfy-kitchen first.")


@torch.no_grad()
def _w6a8_quantize(tensor):
    # Native Comfy Kitchen canonical six-bit packed format (3K/4 bytes).
    qdata, params = AsymW4A8Int8Layout.quantize(
        tensor.contiguous(), group_size=W6A8_QUANT_GROUPSIZE,
        convrot_groupsize=CONVROT_GROUPSIZE,
        scale_dtype=torch.float8_e4m3fn, codebook=False,
        stochastic_rounding=0, bits=6,
    )
    expected_shape = (tensor.size(0), tensor.size(1) * 3 // 4)
    if tuple(qdata.shape) != expected_shape or qdata.dtype != torch.int8:
        raise RuntimeError(f"Expected native INT6 packed shape {expected_shape} (int8 storage), got {tuple(qdata.shape)} {qdata.dtype}")
    if getattr(params, "codebook", None) is not None:
        raise RuntimeError("Unexpected codebook for uniform W6A8 weights")
    if params.group_size != W6A8_QUANT_GROUPSIZE or params.convrot_groupsize != CONVROT_GROUPSIZE:
        raise RuntimeError("Unexpected W6A8 group configuration")
    return qdata, params


@torch.no_grad()
def _probe_w6a8(device, log):
    # Do not install/upgrade packages or silently export INT4 on old kernels.
    try:
        from comfy_kitchen.tensor import QuantizedTensor
        for n, k in ((256, 256), (128, 256), (64, 256)):
            probe = (torch.randn(n, k, generator=torch.Generator(device="cpu").manual_seed(1234)) * 0.05).to(device=device, dtype=torch.bfloat16)
            q, p = _w6a8_quantize(probe)
            state = AsymW4A8Int8Layout.state_dict_tensors(q, p)
            if not {"", "_s_rel", "_s_channel"}.issubset(state):
                raise RuntimeError("Missing canonical W6A8 checkpoint tensors")
            restored = QuantizedTensor(q, "AsymW4A8Int8Layout", p).dequantize().float()
            if restored.shape != probe.shape or not torch.isfinite(restored).all().item():
                raise RuntimeError("W6A8 dequantization probe returned invalid values")
            error = ((restored - probe.float()).norm() / probe.float().norm()).item() * 100
            if not 0 <= error < 15:
                raise RuntimeError(f"Unexpected W6A8 probe relative error: {error:.2f}%")
            log(f"W6A8 preflight OK: {n}x{k}, 6-bit packed weights, group=32, ConvRot=256, relative error={error:.3f}%")
    except Exception as exc:
        raise RuntimeError(f"Native W6A8 is unavailable on {device} in the installed comfy-kitchen: {exc}. No output written; no dependencies changed.") from exc


def convert_model(model_path, model_type, target_format, device, log=_noop_logger, source_kind="model"):
    if not model_path:
        raise ValueError("No model selected.")
    if not os.path.isfile(model_path):
        raise ValueError(f"Model file not found: {model_path}")
    if source_kind not in ("model", "text_encoder"):
        raise ValueError(f"Unsupported source kind: {source_kind}")
    if target_format not in TARGET_FORMATS:
        raise ValueError(f"Unsupported target format: {target_format}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected, but torch.cuda.is_available() is false.")

    _require_quantization_deps(target_format)
    if target_format == "w6a8_convrot":
        _probe_w6a8(device, log)

    configs = load_model_configs()
    input_bytes = os.path.getsize(model_path)
    input_plan = inspect_streaming_input(model_path, log=log)
    orig_meta = input_plan.metadata

    detected_profile = detect_model_profile(input_plan.keys) if source_kind == "model" else None
    if source_kind == "text_encoder":
        active_model_type = TEXT_ENCODER_PROFILE
    elif not model_type or model_type == AUTO_DETECT_PROFILE:
        active_model_type = detected_profile or "Unknown"
        log(f"Auto-detected model profile: {active_model_type}")
    else:
        active_model_type = model_type

    blacklist, fp8_layers, preserve_extended, target_override = get_profile(
        configs, active_model_type, target_format=target_format
    )
    if (
        source_kind == "model"
        and detected_profile is not None
        and detected_profile != active_model_type
    ):
        detected_blacklist, _, _, _ = get_profile(
            configs, detected_profile, target_format=target_format
        )
        added_protections = [name for name in detected_blacklist if name not in blacklist]
        if added_protections:
            blacklist.extend(added_protections)
            log(
                f"Warning: selected profile '{active_model_type}' differs from detected "
                f"architecture '{detected_profile}'. Auto-protecting critical layers: "
                + ", ".join(added_protections)
            )
    # Opt-in per-profile allowlist and dtype preservation. Existing profiles
    # intentionally retain their original selection and preservation policy.
    profile_options = configs["models"].get(active_model_type, {})
    key_pattern = profile_options.get("quantize_key_regex")
    quantize_key_regex = re.compile(key_pattern) if key_pattern else None
    preserve_source_dtype = profile_options.get("preserve_source_dtype", False)
    protected_substrings = () if source_kind == "text_encoder" else FORGE_SENSITIVE_SUBSTRINGS
    source_label = "Text encoder" if source_kind == "text_encoder" else "Model"
    start_time = time.time()
    out_dir = os.path.dirname(model_path)
    base_name = os.path.splitext(os.path.basename(model_path))[0]
    output_path = build_output_path(out_dir, base_name, target_format)

    log(f"{source_label} conversion profile: {active_model_type} | target: {target_format}")
    if target_override:
        removed = target_override.get("blacklist_remove", [])
        added = target_override.get("blacklist_add", [])
        details = []
        if removed:
            details.append("allow=" + ",".join(removed))
        if added:
            details.append("protect=" + ",".join(added))
        if details:
            log("Target-specific profile override: " + " | ".join(details))
    log(f"Converting on: {device}")

    if quantize_key_regex is not None and target_format not in ("fp16", "fp32"):
        if not any(quantize_key_regex.fullmatch(key) for key in input_plan.keys):
            raise ValueError(
                f"No recognized diffusion block weights for {active_model_type}. "
                "Select a native single-file diffusion checkpoint. No output written."
            )
        log("Profile policy: main block weights only; other tensors retain source precision.")

    temp_diffusers_meta = OrderedDict()
    if orig_meta:
        for key, value in orig_meta.items():
            if key != "_quantization_metadata":
                temp_diffusers_meta[key] = value

    input_format = input_plan.input_format
    log(f"Original format: {input_format}")
    log(
        "Memory mode: overlapped streaming pipeline "
        "(async prefetch reader -> GPU compute -> async streaming writer)"
    )

    quant_map = {"format_version": "1.0", "layers": {}}
    counts = Counter()
    reason_counts = Counter()
    coverage_bytes = Counter()
    profile_keep_bytes = Counter()
    global_keep_bytes = Counter()
    matrix_source_bytes = 0
    total = len(input_plan.keys)
    mxfp8_backend = pick_mxfp8_backend(device, log=log) if target_format == "mxfp8" else None
    convrot_target = target_format in ("int8_convrot", "int4_convrot", "w4a8_convrot")
    quant_alignment = 16
    use_cuda = device == "cuda" and torch.cuda.is_available()

    diffusers_meta_bytes = len(
        json.dumps({str(k): str(v) for k, v in temp_diffusers_meta.items()}, separators=(",", ":")).encode("utf-8")
    )
    metadata_hint_bytes = diffusers_meta_bytes + max(4096, total * 128)

    try:
        with StreamingSafetensorsWriter(
            output_path,
            expected_tensor_count=total,
            metadata_hint_bytes=metadata_hint_bytes,
            log=log,
        ) as writer:
            def _emit_preserved(key, tensor):
                preserved, count_name = preserve_tensor(tensor, source_kind, preserve_source_dtype)
                if preserved.device.type != "cpu":
                    preserved = preserved.detach().cpu()
                writer.write_batch([(key, preserved)])
                return count_name

            stream_iter = iter_streaming_input(
                model_path,
                input_plan,
                device=device,
                keep_on_device=use_cuda,
                prefetch=True,
            )

            if target_format in ("fp16", "fp32"):
                target_dtype = torch.float16 if target_format == "fp16" else torch.float32
                for i, (k, v) in enumerate(stream_iter, start=1):
                    if i == 1 or i == total or i % 100 == 0:
                        log(f"Progress: {i}/{total}")
                    if v.dtype.is_floating_point:
                        out_tensor = v.to(target_dtype)
                        counts[target_format] += 1
                    else:
                        out_tensor = v
                        counts["kept"] += 1
                    if out_tensor.device.type != "cpu":
                        out_tensor = out_tensor.detach().cpu()
                    writer.write_batch([(k, out_tensor)])
                    del v, out_tensor
                    _maybe_release_vram(device)
            else:
                for i, (k, v) in enumerate(stream_iter, start=1):
                    if i == 1 or i == total or i % 100 == 0:
                        log(f"Progress: {i}/{total}")

                    source_tensor_bytes = tensor_nbytes(v)
                    if (
                        k.endswith(".weight")
                        and v.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        and v.ndim == 2
                    ):
                        matrix_source_bytes += source_tensor_bytes

                    matched_profile_rule = next((name for name in blacklist if name in k), None)
                    if quantize_key_regex is not None and not quantize_key_regex.fullmatch(k):
                        matched_profile_rule = "outside main block allowlist"
                    if matched_profile_rule is not None:
                        count_name = _emit_preserved(k, v)
                        counts[count_name] += 1
                        coverage_bytes["kept by profile"] += source_tensor_bytes
                        profile_keep_bytes[matched_profile_rule] += source_tensor_bytes
                        del v
                        _maybe_release_vram(device)
                        continue

                    matched_global_rule = next((name for name in protected_substrings if name in k), None)
                    if matched_global_rule is not None:
                        count_name = _emit_preserved(k, v)
                        counts[count_name] += 1
                        coverage_bytes["kept by global protection"] += source_tensor_bytes
                        global_keep_bytes[matched_global_rule] += source_tensor_bytes
                        del v
                        _maybe_release_vram(device)
                        continue

                    basic_candidate = is_quantizable_weight(k, v, protected_substrings=())
                    if target_format in ("fp8", "int8"):
                        candidate = basic_candidate
                    elif convrot_target or target_format == "w6a8_convrot":
                        candidate = basic_candidate
                    else:
                        candidate = can_quantize_weight(
                            k, v, protected_substrings=(), alignment=quant_alignment
                        )

                    if not candidate:
                        count_name = _emit_preserved(k, v)
                        counts[count_name] += 1
                        coverage_bytes["kept non-candidate"] += source_tensor_bytes
                        del v
                        _maybe_release_vram(device)
                        continue

                    base_k_file = k.replace(".weight", "")
                    base_k_meta = base_k_file
                    orig_hw = (int(v.size(0)), int(v.size(1)))

                    def _to_bf16_work_tensor(src_tensor):
                        if src_tensor.device.type == device and src_tensor.dtype == torch.bfloat16:
                            return src_tensor
                        return src_tensor.to(device=device, dtype=torch.bfloat16)

                    if target_format == "fp8" or (fp8_layers and any(name in k for name in fp8_layers)):
                        log(f"FP8: {k}")
                        v_tensor = weight_scale = weight_quantized = None
                        try:
                            try:
                                v_tensor = _to_bf16_work_tensor(v)
                                weight_scale = (v_tensor.abs().max() / 448.0).clamp(min=1e-12).float()
                                weight_quantized = ck.quantize_per_tensor_fp8(v_tensor, weight_scale)
                            except torch.cuda.OutOfMemoryError:
                                if not use_cuda:
                                    raise
                                del weight_quantized, weight_scale, v_tensor
                                weight_quantized = weight_scale = v_tensor = None
                                torch.cuda.empty_cache()
                                v_tensor = _to_bf16_work_tensor(v)
                                weight_scale = (v_tensor.abs().max() / 448.0).clamp(min=1e-12).float()
                                weight_quantized = ck.quantize_per_tensor_fp8(v_tensor, weight_scale)
                            stored_weight = weight_quantized.detach().cpu()
                            stored_scale = weight_scale.to(torch.bfloat16).detach().cpu()
                        finally:
                            del weight_quantized, weight_scale, v_tensor

                        layer_conf = {"format": "float8_e4m3fn"}
                        comfy_tensor = encode_quant_config(layer_conf)
                        writer.write_batch(
                            [
                                (k, stored_weight),
                                (f"{base_k_file}.weight_scale", stored_scale),
                                (f"{base_k_file}.comfy_quant", comfy_tensor),
                            ]
                        )
                        quant_map["layers"][base_k_meta] = layer_conf
                        counts["fp8"] += 1
                        coverage_bytes["fp8"] += source_tensor_bytes
                        coverage_bytes["fp8 stored"] += (
                            tensor_nbytes(stored_weight)
                            + tensor_nbytes(stored_scale)
                            + tensor_nbytes(comfy_tensor)
                        )
                        del v
                        _maybe_release_vram(device)
                        continue

                    requested_int8_convrot = target_format == "int8_convrot"
                    requested_int4_convrot = target_format == "int4_convrot"
                    requested_w4a8_convrot = target_format == "w4a8_convrot"
                    layer_format = target_format
                    layer_gs = best_convrot_groupsize(orig_hw[1]) if convrot_target else None

                    # ConvRot rotates K (in_features), not N.  The previous converter
                    # required both dimensions to satisfy one global alignment, which
                    # left many otherwise valid layers in BF16.  Follow the current
                    # comfy-model-tools policy more closely: pick the largest supported
                    # ConvRot group per layer and only apply format-specific constraints.
                    if requested_int8_convrot:
                        if layer_gs is None or orig_hw[0] < 8:
                            layer_format = None
                    elif requested_int4_convrot:
                        if layer_gs is None or orig_hw[0] < 8:
                            layer_format = None
                        elif orig_hw[1] % INT4_QUANT_GROUPSIZE != 0:
                            layer_format = "int8_convrot_fallback"
                    elif requested_w4a8_convrot:
                        # Current Comfy model tools use W4A8 when K is divisible by
                        # 256 and N>=64, otherwise they fall back to INT8 ConvRot.
                        if orig_hw[1] % CONVROT_GROUPSIZE != 0 or orig_hw[0] < 64:
                            layer_format = (
                                "int8_convrot_fallback"
                                if layer_gs is not None and orig_hw[0] >= 8
                                else None
                            )
                    elif target_format == "w6a8_convrot":
                        # K is the rotated input width. N only has the conservative
                        # minimum used by upstream comfy-model-tools, not K alignment.
                        if (
                            orig_hw[1] < CONVROT_GROUPSIZE
                            or orig_hw[1] % CONVROT_GROUPSIZE != 0
                            or orig_hw[0] < W6A8_MIN_OUT_FEATURES
                        ):
                            layer_format = None

                    if layer_format is None:
                        count_name = _emit_preserved(k, v)
                        counts[count_name] += 1
                        reason_counts["convrot shape kept"] += 1
                        coverage_bytes["convrot shape kept"] += source_tensor_bytes
                        del v
                        _maybe_release_vram(device)
                        continue

                    def quantize_as_int8_convrot(ready_tensor, group_size):
                        return TensorWiseINT8Layout.quantize(
                            ready_tensor,
                            is_weight=True,
                            per_channel=True,
                            convrot=True,
                            convrot_groupsize=group_size,
                        )

                    if layer_format in ("int8", "int8_convrot", "int8_convrot_fallback"):
                        layout = TensorWiseINT8Layout
                        fmt_name = "int8_tensorwise"
                    elif layer_format == "int4_convrot":
                        layout = TensorCoreConvRotW4A4Layout
                        fmt_name = "convrot_w4a4"
                    elif layer_format == "w4a8_convrot":
                        layout = AsymW4A8Int8Layout
                        fmt_name = "asym_w4a8_int8"
                    elif layer_format == "w6a8_convrot":
                        layout = AsymW4A8Int8Layout
                        fmt_name = "w6a8_int8"
                    elif target_format == "mxfp8":
                        layout = TensorCoreMXFP8Layout
                        fmt_name = "mxfp8"
                    else:
                        layout = TensorCoreNVFP4Layout
                        fmt_name = "nvfp4"

                    def _run_primary_quant(ready_tensor):
                        if layer_format in ("int8_convrot", "int8_convrot_fallback"):
                            return quantize_as_int8_convrot(ready_tensor, layer_gs)
                        if layer_format == "int4_convrot":
                            return layout.quantize(
                                ready_tensor,
                                convrot_groupsize=layer_gs,
                                quant_group_size=INT4_QUANT_GROUPSIZE,
                            )
                        if layer_format == "w4a8_convrot":
                            return layout.quantize(
                                ready_tensor,
                                group_size=W4A8_QUANT_GROUPSIZE,
                                convrot_groupsize=CONVROT_GROUPSIZE,
                                scale_dtype=torch.float8_e4m3fn,
                            )
                        if layer_format == "w6a8_convrot":
                            return _w6a8_quantize(ready_tensor)
                        if mxfp8_backend is not None:
                            with ck_registry.use_backend(mxfp8_backend):
                                return layout.quantize(ready_tensor)
                        return layout.quantize(ready_tensor)

                    log_label = layer_format.upper().replace("_FALLBACK", " FALLBACK")
                    log(f"{log_label}: {k}" + (f" (gs={layer_gs})" if layer_gs else ""))

                    # Current Forge kitchen kernels accept FP16/BF16 input only.  Keeping
                    # this tensor in BF16 also avoids creating a large FP32 copy per layer.
                    v_tensor = _to_bf16_work_tensor(v)
                    qdata = params = tensors = v_tensor_ready = None
                    used_format = layer_format
                    try:
                        # Do not cast to float32 here: recent Forge kernels reject it
                        # ("Unsupported dtype code: 0") and the temporary FP32 copy can
                        # exhaust VRAM on large DiTs.
                        v_tensor_ready = v_tensor.contiguous()
                        try:
                            qdata, params = _run_primary_quant(v_tensor_ready)
                        except torch.cuda.OutOfMemoryError:
                            if not use_cuda:
                                raise
                            torch.cuda.empty_cache()
                            qdata, params = _run_primary_quant(v_tensor_ready)
                    except Exception as primary_error:
                        if layer_format == "w6a8_convrot":
                            raise RuntimeError(
                                f"W6A8 quantization failed for {k}: {primary_error}. No output written."
                            ) from primary_error
                        # If a 4-bit backend rejects a layer, use the proven INT8
                        # ConvRot path instead of silently bloating the output with BF16.
                        if layer_format in ("int4_convrot", "w4a8_convrot") and layer_gs is not None and orig_hw[0] >= 8:
                            log(
                                f"Warning: {layer_format} failed for {k}: {primary_error}; "
                                f"trying INT8 ConvRot fallback (gs={layer_gs})"
                            )
                            try:
                                layout = TensorWiseINT8Layout
                                fmt_name = "int8_tensorwise"
                                try:
                                    qdata, params = quantize_as_int8_convrot(v_tensor_ready, layer_gs)
                                except torch.cuda.OutOfMemoryError:
                                    if not use_cuda:
                                        raise
                                    torch.cuda.empty_cache()
                                    qdata, params = quantize_as_int8_convrot(v_tensor_ready, layer_gs)
                                used_format = "int8_convrot_fallback"
                            except Exception as fallback_error:
                                log(f"Warning: INT8 ConvRot fallback also failed for {k}: {fallback_error}")
                                count_name = _emit_preserved(k, v)
                                counts[count_name] += 1
                                reason_counts["quantization failed kept"] += 1
                                coverage_bytes["quantization failed kept"] += source_tensor_bytes
                                qdata = params = None
                        else:
                            log(f"Warning: quantization failed for {k}: {primary_error}")
                            count_name = _emit_preserved(k, v)
                            counts[count_name] += 1
                            reason_counts["quantization failed kept"] += 1
                            coverage_bytes["quantization failed kept"] += source_tensor_bytes
                            qdata = params = None

                    if qdata is not None:
                        tensors = layout.state_dict_tensors(qdata, params)
                        layer_outputs = []
                        stored_bytes = 0
                        for suffix, tensor in tensors.items():
                            out_key = f"{base_k_file}.weight{suffix}"
                            if FLOAT8_E8M0 is not None and tensor.dtype == FLOAT8_E8M0:
                                stored = tensor.view(torch.uint8).detach().cpu()
                            elif tensor.dtype in FP8_DTYPES:
                                stored = tensor.view(torch.uint8).detach().cpu().view(tensor.dtype)
                            else:
                                stored = tensor.detach().cpu()
                            layer_outputs.append((out_key, stored))
                            stored_bytes += tensor_nbytes(stored)

                        layer_conf = {"format": fmt_name}
                        if used_format in ("int8_convrot", "int8_convrot_fallback"):
                            layer_conf["convrot"] = True
                            layer_conf["convrot_groupsize"] = layer_gs
                        elif used_format == "int4_convrot":
                            layer_conf["convrot_groupsize"] = layer_gs
                            layer_conf["quant_group_size"] = INT4_QUANT_GROUPSIZE
                        elif used_format == "w4a8_convrot":
                            layer_conf["group_size"] = W4A8_QUANT_GROUPSIZE
                            layer_conf["convrot_groupsize"] = CONVROT_GROUPSIZE
                        elif used_format in ("mxfp8", "nvfp4") and hasattr(layout, "get_padded_shape"):
                            if tuple(layout.get_padded_shape(orig_hw)) != orig_hw:
                                layer_conf["orig_shape"] = list(orig_hw)

                        if used_format == "w6a8_convrot":
                            layer_conf.update(
                                format="w6a8_int8",
                                group_size=W6A8_QUANT_GROUPSIZE,
                                convrot=True,
                                convrot_groupsize=CONVROT_GROUPSIZE,
                            )
                        comfy_tensor = encode_quant_config(layer_conf)
                        layer_outputs.append((f"{base_k_file}.comfy_quant", comfy_tensor))
                        stored_bytes += tensor_nbytes(comfy_tensor)
                        writer.write_batch(layer_outputs)
                        quant_map["layers"][base_k_meta] = layer_conf
                        count_key = "int8_convrot fallback" if used_format == "int8_convrot_fallback" else used_format
                        counts[count_key] += 1
                        coverage_bytes[count_key] += source_tensor_bytes
                        coverage_bytes[f"{count_key} stored"] += stored_bytes

                    # Release CUDA temporaries and flush allocator cache only when VRAM
                    # headroom gets tight rather than stalling after every single layer.
                    del qdata, params, tensors, v_tensor_ready, v_tensor, v
                    _maybe_release_vram(device)

            if target_format == "w6a8_convrot" and not counts["w6a8_convrot"]:
                raise RuntimeError("No compatible W6A8 layers were converted. No output written.")

            if (
                quantize_key_regex is not None
                and target_format not in ("fp16", "fp32")
                and not quant_map["layers"]
            ):
                raise RuntimeError(
                    f"No compatible layers were converted for {active_model_type}. No output written."
                )

            final_metadata = OrderedDict(temp_diffusers_meta)
            if quant_map["layers"]:
                final_metadata["_quantization_metadata"] = json.dumps(quant_map)
                first_quant_layer = next(iter(quant_map["layers"]))
                log(f"Quantization metadata: {len(quant_map['layers'])} layers, first key: {first_quant_layer}")
            final_metadata["converted_by"] = "Star Ultimate Model Converter"

            log(f"Saving safely | Type: {active_model_type} | Path: {output_path}")
            writer.finalize(final_metadata)
    finally:
        if use_cuda:
            torch.cuda.empty_cache()

    output_bytes = os.path.getsize(output_path)
    duration = time.time() - start_time
    reduction = (1 - output_bytes / input_bytes) * 100 if input_bytes else 0
    size_delta_desc = f"{reduction:.1f}% smaller" if reduction >= 0 else f"{-reduction:.1f}% larger"
    layers_desc = ", ".join(f"{n} {name}" for name, n in counts.most_common())
    if target_format not in ("fp16", "fp32"):
        quantized_coverage_names = tuple(
            dict.fromkeys((target_format, "fp8", "int8_convrot fallback"))
        )
        coverage_parts = []
        for name in (
            *quantized_coverage_names,
            "convrot shape kept",
            "quantization failed kept",
            "kept by profile",
            "kept by global protection",
            "kept non-candidate",
        ):
            num_bytes = coverage_bytes.get(name, 0)
            if num_bytes:
                coverage_parts.append(f"{name}: {format_size(num_bytes)} source")
        if coverage_parts:
            log("Quantization coverage | " + " | ".join(coverage_parts))
        storage_parts = []
        for name in quantized_coverage_names:
            source_num = coverage_bytes.get(name, 0)
            stored_num = coverage_bytes.get(f"{name} stored", 0)
            if source_num and stored_num:
                storage_parts.append(f"{name}: {format_size(source_num)} -> {format_size(stored_num)}")
        if storage_parts:
            log("Quantized storage | " + " | ".join(storage_parts))
        if profile_keep_bytes:
            breakdown = " | ".join(
                f"{name}: {format_size(num_bytes)}"
                for name, num_bytes in profile_keep_bytes.most_common(8)
            )
            log(f"Kept by profile breakdown | {breakdown}")
        if global_keep_bytes:
            breakdown = " | ".join(
                f"{name}: {format_size(num_bytes)}"
                for name, num_bytes in global_keep_bytes.most_common(8)
            )
            log(f"Kept by global protection breakdown | {breakdown}")

        quantized_source_bytes = sum(
            coverage_bytes.get(name, 0)
            for name in quantized_coverage_names
        )
        if matrix_source_bytes:
            matrix_coverage = 100.0 * quantized_source_bytes / matrix_source_bytes
            log(
                f"Matrix quantization coverage | {format_size(quantized_source_bytes)} / "
                f"{format_size(matrix_source_bytes)} = {matrix_coverage:.1f}%"
            )
            if matrix_coverage < 70.0:
                log(
                    "WARNING: Less than 70% of 2D floating-point weight bytes were quantized. "
                    "Check the profile/global-protection breakdown before trusting the output size."
                )
        if reason_counts:
            reasons = ", ".join(f"{n} {name}" for name, n in reason_counts.most_common())
            log(f"ConvRot fallbacks/kept: {reasons}")
    status = "\n".join(
        [
            f"Success ({active_model_type} -> {target_format})",
            f"Input: {os.path.basename(model_path)}",
            f"Original format: {input_format}",
            f"Original size: {format_size(input_bytes)}",
            f"New size: {format_size(output_bytes)} ({size_delta_desc})",
            f"Layers: {layers_desc}",
            f"Device: {device} | Time: {duration:.1f}s",
            f"Saved to: {output_path}",
        ]
    )
    log(status)
    return status, output_path


def convert_text_encoder(model_path, target_format, device, log=_noop_logger):
    if not model_path:
        raise ValueError("No text encoder selected.")
    return convert_model(
        model_path,
        TEXT_ENCODER_PROFILE,
        target_format,
        device,
        log=log,
        source_kind="text_encoder",
    )
