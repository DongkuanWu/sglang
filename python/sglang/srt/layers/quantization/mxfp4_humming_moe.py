from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

logger = logging.getLogger(__name__)


class Mxfp4HummingMoEMethod:
    """MXFP4 (E8M0 scales) MoE quantization method using the Humming runner.

    Serialized MXFP4 uses the checkpoint loader's packed E2M1 weights and
    raw E8M0 bytes directly. Both formats share the Humming packer and runner.

    Used for DeepSeek-V4 FP8 checkpoints when `--moe-runner-backend humming` is
    selected together with `SGLANG_DSV4_FP4_EXPERTS=1` (which sets
    ``Fp8Config.is_fp4_experts``). The FP8 base method handles raw weight
    creation; after load we cast ``w{13,2}_weight_scale_inv`` to
    ``float8_e8m0fnu`` and call ``prepare_humming_moe_layer`` to lay out the
    experts in the format the Humming kernel expects.
    """

    def __init__(self, base_method, prefix: str, *, serialized: bool = False):
        self._base = base_method
        self._serialized = serialized
        self.prefix = prefix

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe.moe_runner import MoeRunner

        if self._serialized:
            self._validate_indexed_config(moe_runner_config)
        self.runner = MoeRunner(MoeRunnerBackend.HUMMING, moe_runner_config)

    def _validate_indexed_config(self, moe_runner_config):
        from sglang.srt.layers.moe.moe_runner.humming import (
            HummingGemmType,
            get_standard_humming_moe_gemm_type,
        )

        cfg = moe_runner_config
        if (
            get_standard_humming_moe_gemm_type() != HummingGemmType.INDEXED
            or cfg.activation != "silu"
            or not cfg.is_gated
            or cfg.gate_up_interleaved
            or cfg.gemm1_alpha is not None
            or cfg.gemm1_beta is not None
            or cfg.gemm1_clamp_limit not in (None, cfg.swiglu_limit)
            or cfg.apply_router_weight_on_input
            or cfg.routed_scaling_factor not in (None, 1.0)
            or cfg.num_fused_shared_experts
            or self._base.use_mega_moe
        ):
            raise ValueError(
                "Serialized MXFP4 Humming requires indexed, split gate/up SiLU experts."
            )

    def get_moe_runner_backend(self, layer):
        return self.runner.runner_backend

    def get_moe_routing_method_type(
        self, layer: Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        return requested_method

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self._base.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.humming_utils import (
            prepare_humming_moe_layer,
        )

        if self._serialized:
            # Keep the original checkpoint byte layout until the Humming packer.
            self._prepare_serialized(layer)
            return

        # FP8 base normalization (ROCm-specific handling etc.)
        self._base.process_weights_after_loading(layer)

        if getattr(layer, "_mega_moe_weights_built", False):
            return

        log_info_on_rank0(
            logger,
            f"Preparing DeepSeekV4 MXFP4 experts for Humming backend "
            f"(layer: {self.prefix})...",
        )

        layer.register_parameter(
            "w13_weight_scale",
            Parameter(
                layer.w13_weight_scale_inv.to(torch.float8_e8m0fnu),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            Parameter(
                layer.w2_weight_scale_inv.to(torch.float8_e8m0fnu),
                requires_grad=False,
            ),
        )
        del layer.w13_weight_scale_inv
        del layer.w2_weight_scale_inv

        prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"})
        layer._dsv4_mxfp4_backend = "humming"

    @torch.no_grad()
    def _prepare_serialized(self, layer: Module) -> None:
        from humming import dtypes

        from sglang.srt.layers.quantization.humming_utils import (
            prepare_humming_moe_layer,
        )

        if self._base.with_bias or layer.params_dtype != torch.bfloat16:
            raise ValueError(
                "Serialized MXFP4 Humming requires BF16 and bias-free experts."
            )
        hidden, inter = layer.hidden_size, layer.intermediate_size_per_partition
        for name, n, k in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
            weight = getattr(layer, f"{name}_weight")
            scale = getattr(layer, f"{name}_weight_scale")
            if (
                weight.dtype != torch.uint8
                or scale.dtype != torch.uint8
                or weight.shape != (layer.num_local_experts, n, k // 2)
                or scale.shape != (layer.num_local_experts, n, k // 32)
                or (scale == 255).any().item()
            ):
                raise ValueError(f"Invalid MXFP4 tensors for {name}.")
            # The common checkpoint loader allocates zero bias placeholders.
            bias = getattr(layer, f"{name}_weight_bias", None)
            if bias is not None:
                if bias.any().item():
                    raise ValueError(f"Unexpected bias for {name}.")
                delattr(layer, f"{name}_weight_bias")

        prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"})
        layer._humming_serialized_mxfp4 = True
        for name in ("w13", "w2"):
            if (
                layer.weight_schemas[name].b_dtype != dtypes.float4e2m1
                or layer.humming_metas[name].a_dtype != dtypes.float8e4m3
                or layer.humming_metas[name].c_dtype != dtypes.bfloat16
            ):
                raise ValueError("Expected native Humming W4A8 with BF16 output.")

    def apply(
        self,
        layer: Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.humming import HummingMoeQuantInfo

        quant_info = HummingMoeQuantInfo(layer=layer)
        return self.runner.run(dispatch_output, quant_info)
