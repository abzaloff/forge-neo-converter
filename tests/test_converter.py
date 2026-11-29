import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import gradio as gr
import safetensors
import safetensors.torch
import torch

import forge_neo_converter_core as core


ROOT = Path(__file__).resolve().parents[1]
UI_SCRIPT = ROOT / "scripts" / "forge_neo_converter.py"


class DummyInt8Layout:
    @staticmethod
    def quantize(tensor, **_kwargs):
        return tensor.to(torch.int8), torch.ones(1, dtype=torch.float32, device=tensor.device)

    @staticmethod
    def state_dict_tensors(qdata, params):
        return {"": qdata, "_scale": params}


class DummyW4A8Layout:
    quantize_kwargs = None

    @classmethod
    def quantize(cls, tensor, **kwargs):
        cls.quantize_kwargs = kwargs
        qdata = tensor[:, ::2].to(torch.int8)
        params = {
            "s_rel": torch.ones(
                tensor.size(0),
                tensor.size(1) // kwargs["group_size"],
                dtype=torch.float32,
                device=tensor.device,
            ),
            "s_channel": torch.ones(tensor.size(0), dtype=torch.float32, device=tensor.device),
        }
        return qdata, params

    @staticmethod
    def state_dict_tensors(qdata, params):
        return {"": qdata, "_s_rel": params["s_rel"], "_s_channel": params["s_channel"]}


class CoreTests(unittest.TestCase):
    def test_text_encoder_weights_are_not_blocked_by_text_prefix(self):
        tensor = torch.zeros((16, 16), dtype=torch.float16)
        key = "text_model.encoder.layers.0.mlp.fc1.weight"

        self.assertFalse(core.can_quantize_weight(key, tensor))
        self.assertTrue(core.can_quantize_weight(key, tensor, protected_substrings=()))

    def test_fp8_coverage_reports_quantized_bytes_without_false_warning(self):
        state_dict = {
            "blocks.0.linear.weight": torch.ones((64, 64), dtype=torch.float16),
        }
        logs = []
        fake_ck = types.SimpleNamespace(
            quantize_per_tensor_fp8=lambda tensor, _scale: tensor.to(torch.int8)
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(state_dict, source)

            with mock.patch.object(core, "ck", fake_ck):
                core.convert_model(
                    source,
                    "Other/Unknown",
                    "fp8",
                    "cpu",
                    log=logs.append,
                )

        coverage_logs = [
            line for line in logs if line.startswith("Matrix quantization coverage")
        ]
        self.assertEqual(len(coverage_logs), 1, logs)
        self.assertIn("= 100.0%", coverage_logs[0])
        self.assertFalse(
            any("Less than 70% of 2D floating-point weight bytes" in line for line in logs),
            logs,
        )

    def test_convrot_group_selection_prefers_256_then_64_then_16(self):
        self.assertEqual(core.best_convrot_groupsize(512), 256)
        self.assertEqual(core.best_convrot_groupsize(192), 64)
        self.assertEqual(core.best_convrot_groupsize(80), 16)
        self.assertIsNone(core.best_convrot_groupsize(24))

    def test_int4_and_w4a8_backend_failures_fall_back_to_int8_convrot(self):
        class FailingLayout:
            @staticmethod
            def quantize(_tensor, **_kwargs):
                raise RuntimeError("synthetic quantization failure")

        for target_format, primary_layout_name in (
            ("int4_convrot", "TensorCoreConvRotW4A4Layout"),
            ("w4a8_convrot", "AsymW4A8Int8Layout"),
        ):
            with self.subTest(target_format=target_format):
                state_dict = {
                    "blocks.0.linear.weight": torch.ones(
                        (64, 256), dtype=torch.float16
                    ),
                }
                logs = []

                with tempfile.TemporaryDirectory() as temp_dir:
                    source = os.path.join(temp_dir, "model-fp16.safetensors")
                    safetensors.torch.save_file(state_dict, source)

                    with (
                        mock.patch.object(core, "ck", object()),
                        mock.patch.object(core, "TensorWiseINT8Layout", DummyInt8Layout),
                        mock.patch.object(core, primary_layout_name, FailingLayout),
                    ):
                        _, output = core.convert_model(
                            source,
                            "Other/Unknown",
                            target_format,
                            "cpu",
                            log=logs.append,
                        )

                    with safetensors.safe_open(output, framework="pt") as handle:
                        metadata = handle.metadata()

                quantization = json.loads(metadata["_quantization_metadata"])
                layer_conf = quantization["layers"]["blocks.0.linear"]
                self.assertEqual(layer_conf["format"], "int8_tensorwise")
                self.assertTrue(layer_conf["convrot"])
                self.assertEqual(layer_conf["convrot_groupsize"], 256)
                self.assertTrue(
                    any("trying INT8 ConvRot fallback" in line for line in logs),
                    logs,
                )

    def test_seedvr_proj_out_override_is_limited_to_convrot_targets(self):
        configs = core.load_model_configs()

        for target_format in (
            "int8_convrot",
            "int4_convrot",
            "w4a8_convrot",
        ):
            with self.subTest(target_format=target_format):
                blacklist, _, _, override = core.get_profile(
                    configs,
                    "SeedVR (All Versions)",
                    target_format=target_format,
                )
                self.assertNotIn("proj_out", blacklist)
                self.assertEqual(override.get("blacklist_remove"), ["proj_out"])

        for target_format in ("fp8", "int8", "mxfp8", "nvfp4", "fp16", "fp32"):
            with self.subTest(target_format=target_format):
                blacklist, _, _, override = core.get_profile(
                    configs,
                    "SeedVR (All Versions)",
                    target_format=target_format,
                )
                self.assertIn("proj_out", blacklist)
                self.assertEqual(override, {})

    def test_high_precision_streaming_does_not_load_full_state_dict(self):
        state_dict = {
            "layer.weight": torch.ones((16, 16), dtype=torch.float16),
            "layer.bias": torch.ones(16, dtype=torch.float16),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-bf16.safetensors")
            safetensors.torch.save_file(state_dict, source)

            with mock.patch.object(
                core.safetensors.torch,
                "load_file",
                side_effect=AssertionError("full state dict load is not allowed"),
            ):
                _, output = core.convert_model(
                    source, "Other/Unknown", "fp16", "cpu"
                )

            converted = safetensors.torch.load_file(output)
            self.assertEqual(set(converted), set(state_dict))

    def test_text_encoder_quantization_uses_profile_and_preserves_embeddings_in_bf16(self):
        state_dict = {
            "text_model.encoder.layers.0.mlp.fc1.weight": torch.ones((16, 16), dtype=torch.float32),
            "text_model.embeddings.token_embedding.weight": torch.ones((16, 16), dtype=torch.float32),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "encoder-bf16.safetensors")
            safetensors.torch.save_file(state_dict, source)

            with (
                mock.patch.object(core, "ck", object()),
                mock.patch.object(core, "TensorWiseINT8Layout", DummyInt8Layout),
            ):
                _, output = core.convert_text_encoder(source, "int8", "cpu")

            converted = safetensors.torch.load_file(output)
            self.assertIn("text_model.encoder.layers.0.mlp.fc1.comfy_quant", converted)
            self.assertEqual(
                converted["text_model.embeddings.token_embedding.weight"].dtype,
                torch.bfloat16,
            )

            with safetensors.safe_open(output, framework="pt") as handle:
                metadata = handle.metadata()
            quantization = json.loads(metadata["_quantization_metadata"])
            self.assertIn("text_model.encoder.layers.0.mlp.fc1", quantization["layers"])

    def test_w4a8_convrot_uses_asym_layout_and_forge_metadata(self):
        state_dict = {
            "model.diffusion_model.blocks.1.attn.proj.weight": torch.ones(
                (256, 256), dtype=torch.float16
            ),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(state_dict, source)
            logs = []

            with (
                mock.patch.object(core, "ck", object()),
                mock.patch.object(core, "AsymW4A8Int8Layout", DummyW4A8Layout),
            ):
                _, output = core.convert_model(
                    source,
                    "Other/Unknown",
                    "w4a8_convrot",
                    "cpu",
                    log=logs.append,
                )

            self.assertEqual(os.path.basename(output), "model-w4a8_convrot.safetensors")
            converted = safetensors.torch.load_file(output)
            layer = "model.diffusion_model.blocks.1.attn.proj"
            self.assertIn(f"{layer}.weight_s_rel", converted, logs)
            self.assertIn(f"{layer}.weight_s_channel", converted)
            self.assertIn(f"{layer}.comfy_quant", converted)
            self.assertEqual(DummyW4A8Layout.quantize_kwargs["group_size"], 16)
            self.assertEqual(DummyW4A8Layout.quantize_kwargs["convrot_groupsize"], 256)
            self.assertEqual(
                DummyW4A8Layout.quantize_kwargs["scale_dtype"],
                torch.float8_e4m3fn,
            )

            with safetensors.safe_open(output, framework="pt") as handle:
                metadata = handle.metadata()
            quantization = json.loads(metadata["_quantization_metadata"])
            self.assertEqual(
                quantization["layers"][layer],
                {
                    "format": "asym_w4a8_int8",
                    "group_size": 16,
                    "convrot_groupsize": 256,
                },
            )

    @unittest.skipUnless(hasattr(torch, "float8_e4m3fn"), "PyTorch has no FP8 dtype")
    def test_streaming_fp8_input_applies_weight_scale_before_fp16_conversion(self):
        state_dict = {
            "layer.weight": torch.ones((16, 16), dtype=torch.float16).to(
                torch.float8_e4m3fn
            ),
            "layer.weight_scale": torch.tensor(2.0, dtype=torch.float32),
            "layer.comfy_quant": core.encode_quant_config(
                {"format": "float8_e4m3fn"}
            ),
        }
        quantization = {
            "format_version": "1.0",
            "layers": {"layer": {"format": "float8_e4m3fn"}},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-fp8.safetensors")
            safetensors.torch.save_file(
                state_dict,
                source,
                metadata={
                    "_quantization_metadata": json.dumps(quantization),
                    "fixture": "streaming-fp8",
                },
            )

            _, output = core.convert_model(
                source, "Other/Unknown", "fp16", "cpu"
            )

            converted = safetensors.torch.load_file(output)
            self.assertEqual(set(converted), {"layer.weight"})
            self.assertEqual(converted["layer.weight"].dtype, torch.float16)
            self.assertTrue(
                torch.equal(
                    converted["layer.weight"],
                    torch.full((16, 16), 2.0, dtype=torch.float16),
                )
            )
            with safetensors.safe_open(output, framework="pt") as handle:
                metadata = handle.metadata()
            self.assertEqual(metadata["fixture"], "streaming-fp8")
            self.assertNotIn("_quantization_metadata", metadata)

    def test_streaming_int8_input_applies_weight_scale_before_fp16_conversion(self):
        state_dict = {
            "layer.weight": torch.ones((16, 16), dtype=torch.int8),
            "layer.weight_scale": torch.tensor(3.0, dtype=torch.float32),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-int8.safetensors")
            safetensors.torch.save_file(state_dict, source)

            _, output = core.convert_model(
                source, "Other/Unknown", "fp16", "cpu"
            )

            converted = safetensors.torch.load_file(output)
            self.assertEqual(set(converted), {"layer.weight"})
            self.assertEqual(converted["layer.weight"].dtype, torch.float16)
            self.assertTrue(
                torch.equal(
                    converted["layer.weight"],
                    torch.full((16, 16), 3.0, dtype=torch.float16),
                )
            )

    def test_streaming_int8_input_without_scale_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-int8.safetensors")
            safetensors.torch.save_file(
                {"layer.weight": torch.ones((16, 16), dtype=torch.int8)},
                source,
            )

            with self.assertRaisesRegex(ValueError, "has no 'layer.weight_scale'"):
                core.convert_model(source, "Other/Unknown", "fp16", "cpu")

            self.assertFalse(os.path.exists(os.path.join(temp_dir, "model-fp16.safetensors")))

    @unittest.skipUnless(hasattr(torch, "float8_e4m3fn"), "PyTorch has no FP8 dtype")
    def test_streaming_scaled_fp8_removes_auxiliary_tensors(self):
        state_dict = {
            "scaled_fp8": torch.tensor(1, dtype=torch.uint8),
            "layer.weight": torch.ones((16, 16), dtype=torch.float16).to(
                torch.float8_e4m3fn
            ),
            "layer.scale_weight": torch.tensor(4.0, dtype=torch.float32),
            "layer.scale_input": torch.tensor(5.0, dtype=torch.float32),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-fp8-scaled.safetensors")
            safetensors.torch.save_file(state_dict, source)

            status, output = core.convert_model(
                source, "Other/Unknown", "fp16", "cpu"
            )

            converted = safetensors.torch.load_file(output)
            self.assertEqual(set(converted), {"layer.weight"})
            self.assertTrue(
                torch.equal(
                    converted["layer.weight"],
                    torch.full((16, 16), 4.0, dtype=torch.float16),
                )
            )
            self.assertIn("[ComfyUI scaled fp8]", status)

    def test_streaming_rejects_incomplete_quantized_layer_before_writing(self):
        state_dict = {
            "layer.weight": torch.ones((16, 16), dtype=torch.uint8),
            "layer.comfy_quant": core.encode_quant_config({"format": "nvfp4"}),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-nvfp4.safetensors")
            safetensors.torch.save_file(state_dict, source)

            with self.assertRaisesRegex(ValueError, "missing required scale tensors"):
                core.convert_model(source, "Other/Unknown", "fp16", "cpu")

            self.assertFalse(os.path.exists(os.path.join(temp_dir, "model-fp16.safetensors")))

    @unittest.skipIf(core.ck is None, "comfy-kitchen is required for real layout tests")
    def test_int8_convrot_converts_cleanly_to_nvfp4_and_preserves_weights(self):
        torch.manual_seed(42)
        orig_weight = torch.randn((64, 256), dtype=torch.bfloat16) * 0.5
        orig_bias = torch.randn((64,), dtype=torch.bfloat16) * 0.1
        state_dict = {
            "blocks.0.attn.qkv.weight": orig_weight,
            "blocks.0.attn.qkv.bias": orig_bias,
            "final_layer.linear.weight": torch.randn((64, 64), dtype=torch.bfloat16) * 0.2,
        }

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev in devices:
            with self.subTest(device=dev), tempfile.TemporaryDirectory() as temp_dir:
                src_bf16 = os.path.join(temp_dir, "krea-bf16.safetensors")
                safetensors.torch.save_file(state_dict, src_bf16)

                _, int8_convrot_path = core.convert_model(
                    src_bf16, "Flux1 / Flux2", "int8_convrot", dev
                )
                self.assertEqual(os.path.basename(int8_convrot_path), "krea-int8_convrot.safetensors")

                status, nvfp4_path = core.convert_model(
                    int8_convrot_path, "Flux1 / Flux2", "nvfp4", dev
                )
                self.assertEqual(os.path.basename(nvfp4_path), "krea-nvfp4.safetensors")
                self.assertIn("int8_convrot", status)

                nvfp4_sd = safetensors.torch.load_file(nvfp4_path)
                self.assertIn("blocks.0.attn.qkv.weight", nvfp4_sd)
                self.assertIn("blocks.0.attn.qkv.weight_scale", nvfp4_sd)
                self.assertIn("blocks.0.attn.qkv.weight_scale_2", nvfp4_sd)
                self.assertIn("blocks.0.attn.qkv.comfy_quant", nvfp4_sd)

                with safetensors.safe_open(nvfp4_path, framework="pt") as handle:
                    nvfp4_meta = handle.metadata()
                quant_meta = json.loads(nvfp4_meta["_quantization_metadata"])
                self.assertEqual(
                    quant_meta["layers"]["blocks.0.attn.qkv"],
                    {"format": "nvfp4"},
                )

                _, fp32_path = core.convert_model(
                    nvfp4_path, "Flux1 / Flux2", "fp32", dev
                )
                reconstructed = safetensors.torch.load_file(fp32_path)["blocks.0.attn.qkv.weight"]
                cos_sim = torch.nn.functional.cosine_similarity(
                    orig_weight.float().flatten(),
                    reconstructed.float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(cos_sim, 0.985, f"Expected high cosine similarity, got {cos_sim}")

    @unittest.skipIf(core.ck is None, "comfy-kitchen is required for real layout tests")
    def test_any_quant_format_can_convert_to_any_other_format(self):
        torch.manual_seed(7)
        orig_weight = torch.randn((64, 256), dtype=torch.bfloat16) * 0.4
        state_dict = {
            "blocks.0.mlp.fc1.weight": orig_weight,
            "blocks.0.mlp.fc1.bias": torch.zeros((64,), dtype=torch.bfloat16),
        }
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        quant_formats = [
            "nvfp4",
            "fp8",
            "mxfp8",
            "int8",
            "int8_convrot",
            "int4_convrot",
            "w4a8_convrot",
        ]
        dst_formats = ["nvfp4", "int8_convrot", "w4a8_convrot", "fp16"]
        if dev == "cuda":
            quant_formats.append("w6a8_convrot")
            dst_formats.append("w6a8_convrot")

        with tempfile.TemporaryDirectory() as temp_dir:
            produced = {}
            for fmt in quant_formats:
                sub_dir = os.path.join(temp_dir, f"src_{fmt}")
                os.makedirs(sub_dir)
                seed_file = os.path.join(sub_dir, "model-bf16.safetensors")
                safetensors.torch.save_file(state_dict, seed_file)
                _, out_path = core.convert_model(seed_file, "Flux1 / Flux2", fmt, dev)
                produced[fmt] = out_path

            for src_fmt, src_path in produced.items():
                for dst_fmt in dst_formats:
                    with self.subTest(src=src_fmt, dst=dst_fmt):
                        pair_dir = os.path.join(temp_dir, f"{src_fmt}_to_{dst_fmt}")
                        os.makedirs(pair_dir)
                        pair_input = os.path.join(pair_dir, os.path.basename(src_path))
                        with open(src_path, "rb") as f_in, open(pair_input, "wb") as f_out:
                            f_out.write(f_in.read())

                        _, dst_path = core.convert_model(pair_input, "Flux1 / Flux2", dst_fmt, dev)
                        dst_sd = safetensors.torch.load_file(dst_path)

                        if dst_fmt == "fp16":
                            self.assertEqual(
                                set(dst_sd.keys()),
                                {"blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc1.bias"},
                            )
                            rec = dst_sd["blocks.0.mlp.fc1.weight"].float()
                        else:
                            with safetensors.safe_open(dst_path, framework="pt") as h:
                                dst_meta = h.metadata()
                            deq_sd = core.dequantize_input(dict(dst_sd), dst_meta, device=dev)
                            self.assertEqual(
                                set(deq_sd.keys()),
                                {"blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc1.bias"},
                            )
                            rec = deq_sd["blocks.0.mlp.fc1.weight"].float()

                        self.assertEqual(tuple(rec.shape), (64, 256))
                        cos_sim = torch.nn.functional.cosine_similarity(
                            orig_weight.float().flatten(),
                            rec.flatten(),
                            dim=0,
                        ).item()
                        self.assertGreater(cos_sim, 0.95, f"{src_fmt} -> {dst_fmt} cos_sim={cos_sim}")

    @unittest.skipIf(core.ck is None, "comfy-kitchen is required for real layout tests")
    def test_padded_mxfp8_and_unscaled_fp8_convert_cleanly_to_nvfp4(self):
        torch.manual_seed(11)
        w_padded = torch.randn((48, 256), dtype=torch.bfloat16) * 0.3
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        with tempfile.TemporaryDirectory() as temp_dir:
            src = os.path.join(temp_dir, "odd-bf16.safetensors")
            safetensors.torch.save_file({"blocks.0.linear.weight": w_padded}, src)

            _, mxfp8_path = core.convert_model(src, "Flux1 / Flux2", "mxfp8", dev)
            _, nvfp4_path = core.convert_model(mxfp8_path, "Flux1 / Flux2", "nvfp4", dev)
            _, fp16_path = core.convert_model(nvfp4_path, "Flux1 / Flux2", "fp16", dev)

            rec = safetensors.torch.load_file(fp16_path)["blocks.0.linear.weight"]
            self.assertEqual(tuple(rec.shape), (48, 256))

            if hasattr(torch, "float8_e4m3fn"):
                raw_fp8_path = os.path.join(temp_dir, "raw-fp8_e4m3fn.safetensors")
                safetensors.torch.save_file(
                    {"blocks.0.linear.weight": w_padded.to(torch.float8_e4m3fn)},
                    raw_fp8_path,
                )
                _, raw_to_nvfp4 = core.convert_model(raw_fp8_path, "Flux1 / Flux2", "nvfp4", dev)
                raw_nvfp4_sd = safetensors.torch.load_file(raw_to_nvfp4)
                self.assertIn("blocks.0.linear.weight_scale_2", raw_nvfp4_sd)

    @unittest.skipIf(core.ck is None, "comfy-kitchen is required for real layout tests")
    def test_krea2_auto_detection_and_wrong_profile_guard_protect_shape_layers(self):
        torch.manual_seed(99)
        krea_sd = {
            "model.diffusion_model.first.weight": torch.randn((128, 64), dtype=torch.bfloat16),
            "model.diffusion_model.first.bias": torch.zeros((128,), dtype=torch.bfloat16),
            "model.diffusion_model.last.linear.weight": torch.randn((64, 128), dtype=torch.bfloat16),
            "model.diffusion_model.last.linear.bias": torch.zeros((64,), dtype=torch.bfloat16),
            "model.diffusion_model.tmlp.0.weight": torch.randn((128, 256), dtype=torch.bfloat16),
            "model.diffusion_model.tproj.1.weight": torch.randn((768, 128), dtype=torch.bfloat16),
            "model.diffusion_model.txtmlp.1.weight": torch.randn((128, 256), dtype=torch.bfloat16),
            "model.diffusion_model.txtfusion.projector.weight": torch.randn((1, 12), dtype=torch.bfloat16),
            "model.diffusion_model.txtfusion.layerwise_blocks.0.prenorm.scale": torch.ones((256,), dtype=torch.bfloat16),
            "model.diffusion_model.blocks.0.attn.wq.weight": torch.randn((128, 256), dtype=torch.bfloat16),
            "model.diffusion_model.blocks.0.attn.wk.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        }
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        for selected_profile in (core.AUTO_DETECT_PROFILE, "Flux1 / Flux2"):
            with self.subTest(selected_profile=selected_profile), tempfile.TemporaryDirectory() as temp_dir:
                src = os.path.join(temp_dir, "krea2-bf16.safetensors")
                safetensors.torch.save_file(krea_sd, src)
                logs = []

                _, nvfp4_path = core.convert_model(
                    src, selected_profile, "nvfp4", dev, log=logs.append
                )
                out_sd = safetensors.torch.load_file(nvfp4_path)

                self.assertEqual(out_sd["model.diffusion_model.first.weight"].dtype, torch.float16)
                self.assertEqual(tuple(out_sd["model.diffusion_model.first.weight"].shape), (128, 64))
                self.assertEqual(out_sd["model.diffusion_model.last.linear.weight"].dtype, torch.float16)
                self.assertNotIn("model.diffusion_model.first.comfy_quant", out_sd)
                self.assertNotIn("model.diffusion_model.last.linear.comfy_quant", out_sd)
                self.assertNotIn("model.diffusion_model.tmlp.0.comfy_quant", out_sd)
                self.assertNotIn("model.diffusion_model.tproj.1.comfy_quant", out_sd)
                self.assertNotIn("model.diffusion_model.txtmlp.1.comfy_quant", out_sd)

                self.assertIn("model.diffusion_model.blocks.0.attn.wq.comfy_quant", out_sd)
                self.assertEqual(out_sd["model.diffusion_model.blocks.0.attn.wq.weight"].dtype, torch.uint8)
                self.assertEqual(tuple(out_sd["model.diffusion_model.blocks.0.attn.wq.weight"].shape), (128, 128))

                first_w = out_sd["model.diffusion_model.first.weight"]
                self.assertEqual(first_w.shape[1] // 4, 16)
                if selected_profile == "Flux1 / Flux2":
                    self.assertTrue(
                        any("Auto-protecting critical layers" in line for line in logs),
                        logs,
                    )

    def test_atomic_save_replaces_existing_output_after_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-bf16.safetensors")
            output = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(
                {"layer.weight": torch.full((16, 16), 2.0, dtype=torch.bfloat16)},
                source,
            )
            safetensors.torch.save_file(
                {"stale": torch.tensor(1, dtype=torch.int64)},
                output,
                metadata={"state": "old"},
            )

            _, converted_path = core.convert_model(
                source, "Other/Unknown", "fp16", "cpu"
            )

            self.assertEqual(converted_path, output)
            converted = safetensors.torch.load_file(output)
            self.assertEqual(set(converted), {"layer.weight"})
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_atomic_save_validation_failure_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-bf16.safetensors")
            output = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(
                {"layer.weight": torch.ones((16, 16), dtype=torch.bfloat16)},
                source,
            )
            safetensors.torch.save_file(
                {"sentinel": torch.tensor(7, dtype=torch.int64)},
                output,
                metadata={"state": "old"},
            )

            with mock.patch.object(
                core,
                "_validate_saved_safetensors",
                side_effect=RuntimeError("validation failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "validation failed"):
                    core.convert_model(source, "Other/Unknown", "fp16", "cpu")

            preserved = safetensors.torch.load_file(output)
            self.assertEqual(set(preserved), {"sentinel"})
            self.assertEqual(preserved["sentinel"].item(), 7)
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_atomic_save_write_failure_preserves_existing_output(self):
        for fail_after_calls in (0, 1):
            with self.subTest(fail_after_calls=fail_after_calls), tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "model-bf16.safetensors")
                output = os.path.join(temp_dir, "model-fp16.safetensors")
                safetensors.torch.save_file(
                    {
                        "layer1.weight": torch.ones((16, 16), dtype=torch.bfloat16),
                        "layer2.weight": torch.full((16, 16), 2.0, dtype=torch.bfloat16),
                    },
                    source,
                )
                safetensors.torch.save_file(
                    {"sentinel": torch.tensor(9, dtype=torch.int64)},
                    output,
                    metadata={"state": "old"},
                )

                orig_write_bytes = core.StreamingSafetensorsWriter._write_bytes
                call_count = {"n": 0}

                def flaky_write_bytes(writer_self, data):
                    idx = call_count["n"]
                    call_count["n"] += 1
                    if idx >= fail_after_calls:
                        raise OSError("disk full")
                    return orig_write_bytes(writer_self, data)

                with mock.patch.object(
                    core.StreamingSafetensorsWriter,
                    "_write_bytes",
                    side_effect=flaky_write_bytes,
                    autospec=True,
                ):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        core.convert_model(source, "Other/Unknown", "fp16", "cpu")

                preserved = safetensors.torch.load_file(output)
                self.assertEqual(set(preserved), {"sentinel"})
                self.assertEqual(preserved["sentinel"].item(), 9)
                self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_save_safetensors_atomic_write_failure_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(
                {"sentinel": torch.tensor(12, dtype=torch.int64)},
                output,
                metadata={"state": "old"},
            )

            with mock.patch.object(
                core.safetensors.torch,
                "save_file",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    core.save_safetensors_atomic(
                        {"layer.weight": torch.ones((8, 8), dtype=torch.float16)},
                        output,
                        {"state": "new"},
                    )

            preserved = safetensors.torch.load_file(output)
            self.assertEqual(set(preserved), {"sentinel"})
            self.assertEqual(preserved["sentinel"].item(), 12)
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_streaming_writer_bit_exact_all_dtypes_and_metadata(self):
        torch.manual_seed(123)
        tensors = {
            "w_fp64": torch.randn((4, 4), dtype=torch.float64),
            "w_fp32": torch.randn((8, 8), dtype=torch.float32),
            "w_fp16": torch.randn((8, 8), dtype=torch.float16),
            "w_bf16": torch.randn((8, 8), dtype=torch.bfloat16),
            "w_i64": torch.randint(-1000, 1000, (4, 4), dtype=torch.int64),
            "w_i32": torch.randint(-1000, 1000, (4, 4), dtype=torch.int32),
            "w_i16": torch.randint(-100, 100, (4, 4), dtype=torch.int16),
            "w_i8": torch.randint(-128, 127, (8, 8), dtype=torch.int8),
            "w_u8": torch.randint(0, 255, (8, 8), dtype=torch.uint8),
            "w_bool": torch.tensor([True, False, True, False], dtype=torch.bool),
            "w_scalar": torch.tensor(3.25, dtype=torch.float32),
            "w_empty": torch.empty((0, 4), dtype=torch.float16),
        }
        if hasattr(torch, "float8_e4m3fn"):
            tensors["w_fp8_e4"] = torch.randn((8, 8), dtype=torch.float16).to(torch.float8_e4m3fn)
        if hasattr(torch, "float8_e5m2"):
            tensors["w_fp8_e5"] = torch.randn((8, 8), dtype=torch.float16).to(torch.float8_e5m2)
        metadata = {"format": "test", "_quantization_metadata": json.dumps({"format_version": "1.0"})}

        with tempfile.TemporaryDirectory() as temp_dir:
            output = os.path.join(temp_dir, "all-dtypes.safetensors")
            with core.StreamingSafetensorsWriter(output, expected_tensor_count=len(tensors)) as writer:
                for key, tensor in tensors.items():
                    writer.write_batch([(key, tensor)])
                writer.finalize(metadata)

            reloaded = safetensors.torch.load_file(output)
            self.assertEqual(set(reloaded.keys()), set(tensors.keys()))
            for key, expected in tensors.items():
                got = reloaded[key]
                self.assertEqual(got.dtype, expected.dtype, key)
                self.assertEqual(tuple(got.shape), tuple(expected.shape), key)
                if expected.numel() > 0:
                    self.assertTrue(
                        torch.equal(
                            got.reshape(-1).view(torch.uint8),
                            expected.reshape(-1).view(torch.uint8),
                        ),
                        key,
                    )
            with safetensors.safe_open(output, framework="pt", device="cpu") as handle:
                self.assertEqual(handle.metadata(), metadata)
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_streaming_writer_header_overflow_repacks_cleanly(self):
        torch.manual_seed(456)
        tensors = {
            f"blocks.{idx}.very_long_layer_name_for_header_overflow_check.weight": torch.randn(
                (16, 16), dtype=torch.bfloat16
            )
            for idx in range(8)
        }
        metadata = {"note": "header overflow repack", "extra": "x" * 256}
        logs = []

        with tempfile.TemporaryDirectory() as temp_dir:
            output = os.path.join(temp_dir, "overflow.safetensors")
            with core.StreamingSafetensorsWriter(
                output,
                expected_tensor_count=len(tensors),
                reserved_header_len=32,
                log=logs.append,
            ) as writer:
                for key, tensor in tensors.items():
                    writer.write_batch([(key, tensor)])
                writer.finalize(metadata)

            self.assertTrue(any("repacking header" in line for line in logs), logs)
            reloaded = safetensors.torch.load_file(output)
            self.assertEqual(set(reloaded.keys()), set(tensors.keys()))
            for key, expected in tensors.items():
                self.assertTrue(
                    torch.equal(
                        reloaded[key].reshape(-1).view(torch.uint8),
                        expected.reshape(-1).view(torch.uint8),
                    )
                )
            with safetensors.safe_open(output, framework="pt", device="cpu") as handle:
                self.assertEqual(handle.metadata(), metadata)
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))

    def test_inspect_and_validate_use_header_only_slices(self):
        comfy_tensor = core.encode_quant_config({"format": "float8_e4m3fn"})
        tensors = {
            "blocks.0.linear.weight": torch.ones((16, 16), dtype=torch.bfloat16),
            "blocks.0.linear.comfy_quant": comfy_tensor,
        }
        metadata = {"format": "header-only-check"}
        get_tensor_calls = []
        orig_safe_open = core.safetensors.safe_open

        class _SpyHandle:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return self._inner.__exit__(exc_type, exc_val, exc_tb)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def get_tensor(self, key):
                get_tensor_calls.append(key)
                return self._inner.get_tensor(key)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "header-only.safetensors")
            safetensors.torch.save_file(tensors, path, metadata=metadata)

            with mock.patch.object(
                core.safetensors,
                "safe_open",
                side_effect=lambda *args, **kwargs: _SpyHandle(orig_safe_open(*args, **kwargs)),
            ):
                plan = core.inspect_streaming_input(path)
                self.assertEqual(plan.keys, ["blocks.0.linear.weight"])
                self.assertEqual(get_tensor_calls, ["blocks.0.linear.comfy_quant"])

                get_tensor_calls.clear()
                core._validate_saved_safetensors(
                    path,
                    {k: (v.dtype, tuple(v.shape)) for k, v in tensors.items()},
                    metadata,
                )
                self.assertEqual(get_tensor_calls, [])

    @unittest.skipUnless(
        torch.cuda.is_available() and core.ck is not None,
        "CUDA and comfy-kitchen are required for GPU streaming pipeline test",
    )
    def test_cuda_streaming_pipeline_avoids_per_layer_empty_cache(self):
        torch.manual_seed(77)
        num_layers = 8
        state_dict = {
            f"double_blocks.{idx}.img_mlp.0.weight": torch.randn((64, 128), dtype=torch.bfloat16) * 0.3
            for idx in range(num_layers)
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            src = os.path.join(temp_dir, "flux-bf16.safetensors")
            safetensors.torch.save_file(state_dict, src)

            orig_empty_cache = torch.cuda.empty_cache
            with mock.patch.object(
                core.torch.cuda,
                "empty_cache",
                wraps=orig_empty_cache,
            ) as empty_cache_spy:
                _, nvfp4_path = core.convert_model(src, "Flux1 / Flux2", "nvfp4", "cuda")

            self.assertLessEqual(empty_cache_spy.call_count, 2, f"Called too often: {empty_cache_spy.call_count}")

            nvfp4_sd = safetensors.torch.load_file(nvfp4_path)
            with safetensors.safe_open(nvfp4_path, framework="pt") as handle:
                nvfp4_meta = handle.metadata()
            deq_sd = core.dequantize_input(dict(nvfp4_sd), nvfp4_meta, device="cuda")
            for key, orig in state_dict.items():
                cos_sim = torch.nn.functional.cosine_similarity(
                    orig.float().flatten(),
                    deq_sd[key].float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(cos_sim, 0.98, f"{key} cos_sim={cos_sim}")

    @unittest.skipUnless(
        torch.cuda.is_available() and core.AsymW4A8Int8Layout is not None,
        "CUDA and AsymW4A8Int8Layout are required for metadata-free W6A8 regression test",
    )
    def test_metadata_free_w6a8_input_is_detected_from_packed_shapes(self):
        torch.manual_seed(2027)
        for n, k in ((64, 256), (128, 512)):
            orig = (torch.randn((n, k), dtype=torch.bfloat16) * 0.05)
            w_cuda = orig.to(device="cuda", dtype=torch.bfloat16)
            variants = [
                (
                    "w6a8_g32",
                    32,
                    *core._w6a8_quantize(w_cuda),
                ),
                (
                    "w6a8_g16",
                    16,
                    *core.AsymW4A8Int8Layout.quantize(
                        w_cuda,
                        group_size=16,
                        convrot_groupsize=256,
                        scale_dtype=torch.float8_e4m3fn,
                        codebook=False,
                        bits=6,
                    ),
                ),
                (
                    "w4a8_g16",
                    16,
                    *core.AsymW4A8Int8Layout.quantize(
                        w_cuda,
                        group_size=16,
                        convrot_groupsize=256,
                        scale_dtype=torch.float8_e4m3fn,
                    ),
                ),
            ]
            for label, expected_gs, qdata, params in variants:
                with self.subTest(shape=(n, k), variant=label), tempfile.TemporaryDirectory() as temp_dir:
                    state_tensors = core.AsymW4A8Int8Layout.state_dict_tensors(qdata, params)
                    sd = {
                        f"blocks.0.linear.weight{suffix}": tensor.cpu()
                        for suffix, tensor in state_tensors.items()
                    }
                    src = os.path.join(temp_dir, "nometa-bf16.safetensors")
                    safetensors.torch.save_file(sd, src)

                    plan = core.inspect_streaming_input(src)
                    spec = plan.dequant_specs["blocks.0.linear.weight"]
                    self.assertEqual(spec["group_size"], expected_gs)
                    self.assertEqual(tuple(spec["orig_shape"]), (n, k))

                    _, fp16_path = core.convert_model(src, "Other/Unknown", "fp16", "cuda")
                    out_sd = safetensors.torch.load_file(fp16_path)
                    self.assertEqual(set(out_sd.keys()), {"blocks.0.linear.weight"})
                    rec = out_sd["blocks.0.linear.weight"]
                    self.assertEqual(tuple(rec.shape), (n, k))
                    cos_sim = torch.nn.functional.cosine_similarity(
                        orig.float().flatten(),
                        rec.float().flatten(),
                        dim=0,
                    ).item()
                    self.assertGreater(cos_sim, 0.95, f"{label} ({n}x{k}) cos_sim={cos_sim}")

    def test_metadata_free_w4a8_family_with_unrecognized_shapes_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "model-bf16.safetensors")
            output = os.path.join(temp_dir, "model-fp16.safetensors")
            safetensors.torch.save_file(
                {
                    "blocks.0.linear.weight": torch.zeros((64, 100), dtype=torch.int8),
                    "blocks.0.linear.weight_s_rel": torch.zeros((64, 7), dtype=torch.uint8),
                    "blocks.0.linear.weight_s_channel": torch.ones((64,), dtype=torch.float32),
                },
                source,
            )
            safetensors.torch.save_file(
                {"sentinel": torch.tensor(42, dtype=torch.int64)},
                output,
                metadata={"state": "old"},
            )

            with self.assertRaisesRegex(ValueError, "Cannot determine W4A8/W6A8 layout"):
                core.convert_model(source, "Other/Unknown", "fp16", "cpu")

            preserved = safetensors.torch.load_file(output)
            self.assertEqual(set(preserved), {"sentinel"})
            self.assertEqual(preserved["sentinel"].item(), 42)
            self.assertFalse(any(name.endswith(".partial") for name in os.listdir(temp_dir)))


class UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = types.ModuleType("modules")
        modules.call_queue = types.SimpleNamespace(wrap_queued_call=lambda fn: fn)
        modules.paths = types.SimpleNamespace(models_path="")
        modules.script_callbacks = types.SimpleNamespace(on_ui_tabs=lambda *_args, **_kwargs: None)
        modules.shared = types.SimpleNamespace(
            cmd_opts=types.SimpleNamespace(ckpt_dirs=[], text_encoder_dirs=[])
        )
        modules.ui = types.SimpleNamespace(refresh_symbol="Refresh")

        ui_components = types.ModuleType("modules.ui_components")

        def tool_button(**kwargs):
            kwargs.pop("tooltip", None)
            return gr.Button(**kwargs)

        ui_components.ToolButton = tool_button

        cls.modules_patch = mock.patch.dict(
            sys.modules,
            {
                "modules": modules,
                "modules.ui_components": ui_components,
            },
        )
        cls.modules_patch.start()

        spec = importlib.util.spec_from_file_location("forge_neo_converter_ui_tests", UI_SCRIPT)
        cls.converter_ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.converter_ui)

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    def test_text_encoder_scanner_uses_forge_and_configured_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_root = os.path.join(temp_dir, "models")
            native_dir = os.path.join(models_root, "text_encoder")
            extra_dir = os.path.join(temp_dir, "extra_text_encoders")
            os.makedirs(native_dir)
            os.makedirs(extra_dir)

            native_file = os.path.join(native_dir, "clip_l.safetensors")
            extra_file = os.path.join(extra_dir, "t5", "t5xxl.safetensors")
            os.makedirs(os.path.dirname(extra_file))
            Path(native_file).touch()
            Path(extra_file).touch()

            self.converter_ui.paths.models_path = models_root
            self.converter_ui.shared.cmd_opts.text_encoder_dirs = [extra_dir]

            choices = self.converter_ui.list_text_encoder_choices()

            self.assertEqual(choices, ["clip_l.safetensors", "t5/t5xxl.safetensors"])
            self.assertEqual(
                self.converter_ui.resolve_text_encoder_path("clip_l.safetensors"),
                native_file,
            )

    def test_converter_ui_builds_both_modes(self):
        with tempfile.TemporaryDirectory() as models_root:
            self.converter_ui.paths.models_path = models_root
            self.converter_ui.shared.cmd_opts.ckpt_dirs = []
            self.converter_ui.shared.cmd_opts.text_encoder_dirs = []

            tabs = self.converter_ui.create_converter_tab()

            self.assertEqual([(title, elem_id) for _, title, elem_id in tabs], [
                ("Converter", "forge_neo_converter_tab")
            ])
            config = tabs[0][0].get_config_file()
            tab_labels = {
                component["props"].get("label")
                for component in config["components"]
                if component["type"] == "tabitem"
            }
            self.assertEqual(tab_labels, {"Model mode", "Text encoder mode"})
            model_dropdown = next(c for c in config["components"]
                                  if c["props"].get("elem_id") == "forge_neo_converter_model_type")
            choices = [value for _, value in model_dropdown["props"]["choices"]]
            self.assertIn("MOSS", choices)
            self.assertIn("MiniMax H3", choices)
            self.assertNotIn("Text-Encoder", choices)
            self.assertEqual(model_dropdown["props"]["value"], self.converter_ui.AUTO_DETECT_PROFILE)

    def test_ui_recovers_from_stale_cached_core_module(self):
        stale_core = types.ModuleType("forge_neo_converter_core")
        stale_core.__file__ = str(ROOT / "forge_neo_converter_core.py")
        stale_core.TARGET_FORMATS = ["fp16"]

        with mock.patch.dict(sys.modules, {"forge_neo_converter_core": stale_core}):
            spec = importlib.util.spec_from_file_location(
                "forge_neo_converter_stale_core_test",
                UI_SCRIPT,
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            self.assertTrue(hasattr(module.converter_core, "convert_text_encoder"))
            self.assertTrue(hasattr(module.converter_core, "STREAMING_PIPELINE_ENABLED"))
            self.assertTrue(hasattr(module.converter_core, "AUTO_DETECT_PROFILE"))
            self.assertTrue(hasattr(module.converter_core, "ANY_QUANT_INPUT_SUPPORTED"))
            self.assertEqual(module.TEXT_ENCODER_PROFILE, "Text-Encoder")
            self.assertIn("w4a8_convrot", module.TARGET_FORMATS)


if __name__ == "__main__":
    unittest.main()
