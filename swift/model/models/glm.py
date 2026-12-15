# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import transformers
from packaging import version
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.tokenization_auto import get_tokenizer_config
from typing import Any, Dict, Type

from swift.template import TemplateType
from swift.utils import Processor, get_device_count, get_dist_setting, get_env_args, get_logger, safe_snapshot_download
from ..constant import LLMModelType, MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..patcher import (get_original_forward, patch_get_input_embeddings, patch_module_forward,
                       patch_output_to_input_device)
from ..register import ModelLoader, register_model

logger = get_logger()


def remove_property(tokenizer_cls: Type[PreTrainedTokenizerBase], tokenizer_config: Dict[str, Any]) -> None:
    for k, v in tokenizer_cls.__dict__.items():
        if k.endswith('_token') and isinstance(v, property) and k in tokenizer_config:
            setattr(tokenizer_cls, k, tokenizer_config[k])


def _patch_tokenizer(tokenizer):
    tokenizer_cls = tokenizer.__class__
    if hasattr(tokenizer_cls, '_origin_pad'):
        return
    tokenizer_cls._origin_pad = tokenizer_cls._pad
    parameters = inspect.signature(tokenizer_cls._origin_pad).parameters

    def _pad(self, *args, **kwargs):
        if 'padding_side' in kwargs and kwargs['padding_side'] is None and 'padding_side' not in parameters:
            kwargs.pop('padding_side')
        return tokenizer_cls._origin_pad(self, *args, **kwargs)

    tokenizer_cls._pad = _pad


class ChatGLMLoader(ModelLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        if model_kwargs.get('quantization_config') is not None:
            model_kwargs['quantization_config'].llm_int8_skip_modules = ['output_layer']
        model = super().get_model(model_dir, config, processor, model_kwargs)
        from torch.nn import CrossEntropyLoss
        __old_forward = CrossEntropyLoss.forward

        def cross_entropy_forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            target = target.to(device=inputs.device)
            return __old_forward(self, inputs, target)

        CrossEntropyLoss.forward = cross_entropy_forward
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        # fix transformers>=4.34 bug
        if version.parse(transformers.__version__) >= version.parse('4.34'):
            tokenizer_config = get_tokenizer_config(model_dir)
            class_ref = tokenizer_config['auto_map']['AutoTokenizer'][0]
            tokenizer_cls: Type[PreTrainedTokenizerBase] = get_class_from_dynamic_module(class_ref, model_dir)
            tokenizer_cls._auto_class = 'AutoTokenizer'
            remove_property(tokenizer_cls, tokenizer_config)
            tokenizer = tokenizer_cls.from_pretrained(model_dir, trust_remote_code=True)
        else:
            tokenizer = super().get_processor(model_dir, config)
        _patch_tokenizer(tokenizer)
        return tokenizer


register_model(
    ModelMeta(
        LLMModelType.chatglm2, [
            ModelGroup([
                Model('ZhipuAI/chatglm2-6b', 'zai-org/chatglm2-6b'),
                Model('ZhipuAI/chatglm2-6b-32k', 'zai-org/chatglm2-6b-32k')
            ],
                       requires=['transformers<4.42']),
            ModelGroup(
                [Model('ZhipuAI/codegeex2-6b', 'zai-org/codegeex2-6b')],
                requires=['transformers<4.34'],
                tags=['coding'],
            ),
        ],
        ChatGLMLoader,
        template=TemplateType.chatglm2,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm))

register_model(
    ModelMeta(
        LLMModelType.chatglm3, [
            ModelGroup([
                Model('ZhipuAI/chatglm3-6b', 'zai-org/chatglm3-6b'),
                Model('ZhipuAI/chatglm3-6b-base', 'zai-org/chatglm3-6b-base'),
                Model('ZhipuAI/chatglm3-6b-32k', 'zai-org/chatglm3-6b-32k'),
                Model('ZhipuAI/chatglm3-6b-128k', 'zai-org/chatglm3-6b-128k'),
            ])
        ],
        ChatGLMLoader,
        template=TemplateType.chatglm4,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.chatglm))


class ChatGLM4Loader(ChatGLMLoader):

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer = super().get_processor(model_dir, config)
        if len(tokenizer.encode('<|user|>', add_special_tokens=False)) > 1:
            for k in tokenizer.special_tokens.keys():
                tokenizer.add_tokens(k)
        return tokenizer


register_model(
    ModelMeta(
        LLMModelType.chatglm4,
        [
            ModelGroup([
                Model('ZhipuAI/glm-4-9b-chat', 'zai-org/glm-4-9b-chat'),
                Model('ZhipuAI/glm-4-9b', 'zai-org/glm-4-9b'),
                Model('ZhipuAI/glm-4-9b-chat-1m', 'zai-org/glm-4-9b-chat-1m'),
            ]),
            ModelGroup([
                Model('ZhipuAI/LongWriter-glm4-9b', 'zai-org/LongWriter-glm4-9b'),
            ])
        ],
        ChatGLM4Loader,
        template=TemplateType.chatglm4,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm,
        requires=['transformers>=4.42'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm4,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4-9B-0414', 'zai-org/GLM-4-9B-0414'),
                Model('ZhipuAI/GLM-4-32B-0414', 'zai-org/GLM-4-32B-0414'),
                Model('ZhipuAI/GLM-4-32B-Base-0414', 'zai-org/GLM-4-32B-Base-0414'),
                Model('ZhipuAI/GLM-Z1-9B-0414', 'zai-org/GLM-Z1-9B-0414'),
                Model('ZhipuAI/GLM-Z1-32B-0414', 'zai-org/GLM-Z1-32B-0414'),
            ], TemplateType.glm4),
            ModelGroup([
                Model('ZhipuAI/GLM-Z1-Rumination-32B-0414', 'zai-org/GLM-Z1-Rumination-32B-0414'),
            ], TemplateType.glm4_z1_rumination)
        ],
        requires=['transformers>=4.51'],
        architectures=['Glm4ForCausalLM'],
    ))

register_model(
    ModelMeta(
        LLMModelType.codegeex4,
        [ModelGroup([
            Model('ZhipuAI/codegeex4-all-9b', 'zai-org/codegeex4-all-9b'),
        ])],
        ChatGLM4Loader,
        template=TemplateType.codegeex4,
        requires=['transformers<4.42'],
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm,
        tags=['coding'],
    ))


class ChatGLM4vLoader(ChatGLMLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        # fix device_map 4
        n_gpu = get_device_count()
        local_world_size = get_dist_setting()[3]
        if n_gpu // local_world_size >= 4:
            for layer in model.transformer.vision.transformer.layers:
                patch_output_to_input_device(layer.mlp)
                patch_output_to_input_device(layer.post_attention_layernorm)
            device = next(model.transformer.vision.linear_proj.parameters()).device
            model.transformer.vision.boi.data = model.transformer.vision.boi.to(device)
            model.transformer.vision.eoi.data = model.transformer.vision.eoi.to(device)
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        processor = super().get_processor(model_dir, config)
        processor.init_kwargs['image_size'] = 1120
        return processor


register_model(
    ModelMeta(
        MLLMModelType.chatglm4v,
        [
            ModelGroup(
                [
                    Model('ZhipuAI/glm-4v-9b', 'zai-org/glm-4v-9b'),
                ],
                requires=['transformers>=4.42,<4.45'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/cogagent-9b-20241220', 'zai-org/cogagent-9b-20241220'),
                ],
                requires=['transformers>=4.42'],
            )
        ],
        ChatGLM4vLoader,
        template=TemplateType.chatglm4v,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm4v,
    ))


class GLM4vLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm4vForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm4vForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm4v,
        [
            ModelGroup(
                [
                    Model('ZhipuAI/GLM-4.1V-9B-Base', 'zai-org/GLM-4.1V-9B-Base'),
                    Model('ZhipuAI/GLM-4.1V-9B-Thinking', 'zai-org/GLM-4.1V-9B-Thinking'),
                    Model('ZhipuAI/AutoGLM-Phone-9B', 'zai-org/AutoGLM-Phone-9B')
                ],
                template=TemplateType.glm4v,
                requires=['transformers>=4.53'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/Glyph', 'zai-org/Glyph'),
                ],
                template=TemplateType.glm4_5v,
                requires=['transformers>=4.57'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/GLM-4.6V-Flash', 'zai-org/GLM-4.6V-Flash'),
                ],
                template=TemplateType.glm4_5v,
                requires=['transformers>=5.0.0.dev'],
            ),
        ],
        GLM4vLoader,
        model_arch=ModelArch.glm4v,
        architectures=['Glm4vForConditionalGeneration'],
    ))


class CogVLMLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        logger.warning('CogAgent with FusedLayerNorm will cause an training loss of NAN, '
                       'to avoid this, please uninstall apex.')
        logger.info('Please ignore the unimported warning.')
        return super().get_model(model_dir, *args, **kwargs)

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer_dir = safe_snapshot_download('AI-ModelScope/vicuna-7b-v1.5', download_model=False, check_local=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        return tokenizer


register_model(
    ModelMeta(
        MLLMModelType.cogvlm, [
            ModelGroup([
                Model('ZhipuAI/cogvlm-chat', 'zai-org/cogvlm-chat-hf'),
            ]),
        ],
        CogVLMLoader,
        template=TemplateType.cogvlm,
        architectures=['CogVLMForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogagent_chat, [
            ModelGroup([
                Model('ZhipuAI/cogagent-chat', 'zai-org/cogagent-chat-hf'),
            ]),
        ],
        CogVLMLoader,
        template=TemplateType.cogagent_chat,
        architectures=['CogAgentForCausalLM'],
        requires=['transformers<4.42', 'timm'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogagent_vqa, [ModelGroup([
            Model('ZhipuAI/cogagent-vqa', 'zai-org/cogagent-vqa-hf'),
        ])],
        CogVLMLoader,
        template=TemplateType.cogagent_vqa,
        architectures=['CogAgentForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))


class CogVLM2Loader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        # fix device map 4
        for layer in model.model.vision.transformer.layers:
            patch_output_to_input_device(layer.mlp)
            patch_output_to_input_device(layer.post_attention_layernorm)

        device = next(model.model.vision.linear_proj.parameters()).device
        model.model.vision.boi.data = model.model.vision.boi.to(device)
        model.model.vision.eoi.data = model.model.vision.eoi.to(device)
        return model


register_model(
    ModelMeta(
        MLLMModelType.cogvlm2, [
            ModelGroup([
                Model('ZhipuAI/cogvlm2-llama3-chat-19B', 'zai-org/cogvlm2-llama3-chat-19B'),
                Model('ZhipuAI/cogvlm2-llama3-chinese-chat-19B', 'zai-org/cogvlm2-llama3-chinese-chat-19B'),
            ]),
        ],
        CogVLM2Loader,
        template=TemplateType.cogvlm2,
        architectures=['CogVLMForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogvlm2_video,
        [
            ModelGroup([
                Model('ZhipuAI/cogvlm2-video-llama3-chat', 'zai-org/cogvlm2-video-llama3-chat'),
            ]),
        ],
        CogVLM2Loader,
        template=TemplateType.cogvlm2_video,
        architectures=['CogVLMVideoForCausalLM'],
        requires=['decord', 'pytorchvideo', 'transformers>=4.42'],
        model_arch=ModelArch.cogvlm,
        tags=['video'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm_edge,
        [
            ModelGroup([
                Model('ZhipuAI/glm-edge-1.5b-chat', 'zai-org/glm-edge-1.5b-chat'),
                Model('ZhipuAI/glm-edge-4b-chat', 'zai-org/glm-edge-4b-chat'),
            ]),
        ],
        template=TemplateType.chatglm4,
        architectures=['GlmForCausalLM'],
        requires=['transformers>=4.46'],
    ))


class GLMEdgeVLoader(ModelLoader):

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        from transformers import AutoImageProcessor
        self.auto_tokenizer_cls = AutoImageProcessor
        return super().get_processor(model_dir, config)


register_model(
    ModelMeta(
        MLLMModelType.glm_edge_v,
        [
            ModelGroup([
                Model('ZhipuAI/glm-edge-v-2b', 'zai-org/glm-edge-v-2b'),
                Model('ZhipuAI/glm-edge-4b-chat', 'zai-org/glm-edge-4b-chat'),
            ]),
        ],
        GLMEdgeVLoader,
        template=TemplateType.glm_edge_v,
        architectures=['GlmForCausalLM'],
        requires=['transformers>=4.46'],
        model_arch=ModelArch.glm_edge_v,
        tags=['vision'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm4_moe,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.5-Air-Base', 'zai-org/GLM-4.5-Air-Base'),
                Model('ZhipuAI/GLM-4.5-Air', 'zai-org/GLM-4.5-Air'),
                Model('ZhipuAI/GLM-4.5-Air-FP8', 'zai-org/GLM-4.5-Air-FP8'),
                Model('ZhipuAI/GLM-4.5-Base', 'zai-org/GLM-4.5-Base'),
                Model('ZhipuAI/GLM-4.5', 'zai-org/GLM-4.5'),
                Model('ZhipuAI/GLM-4.5-FP8', 'zai-org/GLM-4.5-FP8'),
            ], TemplateType.glm4_5),
            ModelGroup([
                Model('ZhipuAI/GLM-4.6', 'zai-org/GLM-4.6'),
                Model('ZhipuAI/GLM-4.6-FP8', 'zai-org/GLM-4.6-FP8'),
            ], TemplateType.glm4_5),
            ModelGroup([
                Model('ZhipuAI/GLM-4.7', 'zai-org/GLM-4.7'),
                Model('ZhipuAI/GLM-4.7-FP8', 'zai-org/GLM-4.7-FP8'),
            ], TemplateType.glm4_7),
        ],
        requires=['transformers>=4.54'],
        architectures=['Glm4MoeForCausalLM'],
    ))


def _glm4_musa_rms_norm(self, hidden_states):
    if (hidden_states.device.type == 'musa' and hidden_states.dtype == self.weight.dtype == torch.bfloat16
            and self.weight.is_contiguous() and 0 < hidden_states.numel() < 2**31):
        # The KV projection supplies a slice of a wider [batch, tokens, channels] tensor.
        packed_rows = (
            hidden_states.ndim == 3 and hidden_states.stride(2) == 1
            and hidden_states.stride(1) >= hidden_states.size(2)
            and hidden_states.stride(0) == hidden_states.size(1) * hidden_states.stride(1))
        if hidden_states.is_contiguous() or packed_rows:
            from .glm_musa_rms_norm import glm_bf16_rms_norm
            return glm_bf16_rms_norm(hidden_states, self.weight, self.variance_epsilon)
    return type(self).forward(self, hidden_states)


def _glm4_musa_sorted_experts(self, hidden_states, top_k_index, top_k_weights):
    if self.config.model_type != 'glm4_moe_lite':
        raise ValueError('musa_sorted experts require glm4_moe_lite.')
    output = torch.zeros_like(hidden_states)
    if top_k_index.numel() == 0:
        return output
    # GLM eager uses torch.where on [slot, token] per expert. Keep the same GEMM row and addition order.
    num_tokens = hidden_states.shape[0]
    experts, order = top_k_index.T.reshape(-1).sort(stable=True)
    boundaries = torch.arange(self.num_experts + 1, device=experts.device, dtype=experts.dtype)
    sizes = torch.searchsorted(experts, boundaries).diff().tolist()
    token_groups = (order % num_tokens).split(sizes)
    slot_groups = (order // num_tokens).split(sizes)

    # Unbind lets autograd assemble each packed weight gradient once for all experts.
    gate_up_weights = self.gate_up_proj.unbind()
    down_weights = self.down_proj.unbind()
    for tokens, slots, gate_up, down in zip(token_groups, slot_groups, gate_up_weights, down_weights):
        if tokens.numel() == 0:
            continue
        gate, up = torch.nn.functional.linear(hidden_states[tokens], gate_up).chunk(2, dim=-1)
        values = torch.nn.functional.linear(self.act_fn(gate) * up, down)
        weighted = values * top_k_weights[tokens, slots, None]
        output.index_add_(0, tokens, weighted.to(hidden_states.dtype))
    return output


def _glm4_musa_mlp(self, x):
    gate, up = self.gate_proj(x), self.up_proj(x)
    if (gate.device.type == 'musa' and gate.dtype == up.dtype == torch.bfloat16 and gate.is_contiguous()
            and up.is_contiguous() and gate.numel()):
        from .glm_musa_swiglu import SplitSwiGLU
        width = gate.size(-1)
        activated = SplitSwiGLU.apply(gate.view(-1, width), up.view(-1, width)).view_as(gate)
    else:
        activated = self.act_fn(gate) * up
    return self.down_proj(activated)


def _glm4_musa_router(self, hidden_states):
    if hidden_states.device.type != 'musa' or self.num_group != 1 or self.topk_group != 1:
        return type(self).forward(self, hidden_states)
    logits = torch.nn.functional.linear(hidden_states.view(-1, self.hidden_dim).float(), self.weight.float())
    scores = logits.sigmoid()
    # With one group every expert is eligible. Keep the same topk call, including its tie ordering.
    indices = torch.topk(scores + self.e_score_correction_bias, k=self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    if self.norm_topk_prob:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices


def _patch_glm4_musa_rope(module, native=False):
    from functools import update_wrapper
    from types import FunctionType

    # As in ling3_compat, replace a free function only in this instance's forward.
    forward = get_original_forward(module)
    raw = getattr(forward, '__func__', forward)
    if (getattr(module, '_patched', False) or not isinstance(raw, FunctionType)
            or 'apply_rotary_pos_emb_interleave' not in raw.__code__.co_names):
        return False
    if native:
        # The native phase representation assumes unit-magnitude cos/sin tables.
        if (getattr(module.config, 'rope_parameters', None) or {}).get('rope_type') != 'default':
            return False
        from .glm_musa_native import native_interleaved_rope as glm_interleaved_rope
    else:
        from .glm_musa_rope import glm_interleaved_rope
    local = FunctionType(raw.__code__, dict(raw.__globals__, apply_rotary_pos_emb_interleave=glm_interleaved_rope),
                         raw.__name__, raw.__defaults__, raw.__closure__)
    local.__kwdefaults__ = raw.__kwdefaults__
    patch_module_forward(module, update_wrapper(local, raw))
    return True


class Glm4MoeLiteLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        if self.experts_impl == 'musa_sorted':
            from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
            ALL_EXPERTS_FUNCTIONS.register('musa_sorted', _glm4_musa_sorted_experts)
        elif self.experts_impl in ('musa_mate', 'musa_mate_backward'):
            from functools import partial
            from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

            from .glm_musa_moe import glm_mate_experts
            native_forward = self.experts_impl == 'musa_mate_backward'
            ALL_EXPERTS_FUNCTIONS.register(self.experts_impl, partial(glm_mate_experts, native_forward=native_forward))
        model = super().get_model(model_dir, *args, **kwargs)
        native = get_env_args('musa_native_glm_kernels', bool, False)
        if get_env_args('musa_mate_attn_bwd', bool, False) and model.config._attn_implementation == 'flash_attention_3':
            from .glm_musa_attention import register_glm_mate_backward
            register_glm_mate_backward()
        qkv_layout = get_env_args('musa_qkv_layout', bool, False)
        direct_kv = get_env_args('musa_kv_direct_backward', bool, False)
        rope = get_env_args('musa_rope', bool, native)
        if qkv_layout:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteAttention

            from .glm_musa_qkv import qkv_attention
            attentions = [m for m in model.modules() if isinstance(m, Glm4MoeLiteAttention)]
            if not (attentions and native and rope and direct_kv):
                raise ValueError('MUSA_QKV_LAYOUT requires GLM-4 MoE Lite, native MUSA kernels, RoPE and direct KV')
            for module in attentions:
                if (getattr(module, '_patched', False) or not module.config.rope_interleave
                        or (module.config.rope_parameters or {}).get('rope_type') != 'default'
                        or module.q_lora_rank is None or module.num_heads % 4
                        or (module.qk_nope_head_dim, module.qk_rope_head_dim, module.v_head_dim) != (192, 64, 256)):
                    raise ValueError('MUSA_QKV_LAYOUT requires GLM-4.7-Flash MLA with default interleaved RoPE')
                patch_module_forward(module, qkv_attention)
            logger.info(f'Enabled MUSA QKV layout for {len(attentions)} GLM-4 MoE Lite attention modules.')
        elif direct_kv:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteAttention
            from types import MethodType

            from .glm_musa_native import expand_kv
            attentions = [m for m in model.modules() if isinstance(m, Glm4MoeLiteAttention) and hasattr(m, 'expand_kv')]
            for module in attentions:
                module.expand_kv = MethodType(expand_kv, module)
            logger.info(f'Enabled direct KV backward for {len(attentions)} GLM-4 MoE Lite attention modules.')
        if get_env_args('musa_chunked_ce', bool, False):
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteForCausalLM

            from .glm_musa_cross_entropy import glm_chunked_causal_lm_loss, register_chunked_linear_ce
            if isinstance(model, Glm4MoeLiteForCausalLM):
                model.loss_function = glm_chunked_causal_lm_loss
                chunk_size = get_env_args('musa_linear_ce_chunk_size', int, 0)
                if chunk_size < 0:
                    raise ValueError('MUSA_LINEAR_CE_CHUNK_SIZE must be nonnegative.')
                if chunk_size:
                    register_chunked_linear_ce(model, chunk_size)
                else:
                    logger.info('Enabled MUSA FP32 cross-entropy in chunks of 256 logit rows.')
        if self.experts_impl in ('musa_mate', 'musa_mate_backward'):
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteExperts
            expert_options = {
                'musa_moe_combine': 'top-4 output combination',
                'musa_moe_combine_backward': 'top-4 output combination backward',
                'musa_moe_swiglu': 'packed expert SwiGLU',
                'musa_moe_dispatch_backward': 'top-4 dispatch backward',
            }
            if self.experts_impl == 'musa_mate_backward':
                expert_options['musa_moe_direct_output'] = 'direct expert projection output'
            for option, label in expert_options.items():
                if get_env_args(option, bool, native and option == 'musa_moe_swiglu'):
                    experts = [m for m in model.modules() if isinstance(m, Glm4MoeLiteExperts)]
                    for module in experts:
                        setattr(module, f'_{option}', True)
                        if native and option == 'musa_moe_swiglu':
                            module._musa_native_swiglu = True
                    if native and option == 'musa_moe_swiglu':
                        label = 'torch_musa F.swish_glu for routed experts'
                    logger.info(f'Enabled MUSA {label} for {len(experts)} GLM-4 MoE Lite modules.')
        shared = get_env_args('musa_moe_shared', bool, False)
        swiglu = get_env_args('musa_mlp_swiglu', bool, native)
        if shared and not (swiglu and native):
            raise ValueError('MUSA_MOE_SHARED requires native MUSA SwiGLU')
        if swiglu:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteMLP, Glm4MoeLiteMoE

            from .glm_musa_native import native_mlp, shared_mlp
            mlps = [m for m in model.modules() if isinstance(m, Glm4MoeLiteMLP) and m.config.hidden_act == 'silu']
            joined = set()
            if shared:
                joined = {m.shared_experts for m in model.modules() if isinstance(m, Glm4MoeLiteMoE)}
                if not joined or not joined.issubset(mlps):
                    raise ValueError('MUSA_MOE_SHARED requires GLM-4 MoE Lite shared experts with SiLU')
                for module in joined:
                    if (getattr(module, '_patched', False) or module.gate_proj.bias is not None
                            or module.up_proj.bias is not None):
                        raise ValueError('MUSA_MOE_SHARED requires unpatched, bias-free gate and up projections')
                logger.info(f'Enabled joined gate/up for {len(joined)} GLM-4 MoE Lite shared experts.')
            for module in mlps:
                forward = native_mlp if native else _glm4_musa_mlp
                patch_module_forward(module, shared_mlp if module in joined else forward)
            impl = 'torch_musa F.swish_glu' if native else 'Triton SwiGLU'
            logger.info(f'Enabled {impl} for {len(mlps)} dense/shared GLM-4 MoE Lite MLPs.')
        if get_env_args('musa_rms_norm', bool, native):
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRMSNorm
            norms = [module for module in model.modules() if isinstance(module, Glm4MoeLiteRMSNorm)]
            from .glm_musa_native import native_rms_norm
            for module in norms:
                patch_module_forward(module, native_rms_norm if native else _glm4_musa_rms_norm)
            impl = 'torch_musa torch.rms_norm' if native else 'Triton RMSNorm'
            logger.info(f'Enabled {impl} for {len(norms)} GLM-4 MoE Lite modules.')
        if get_env_args('musa_router', bool, False):
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteTopkRouter
            routers = [
                m for m in model.modules() if isinstance(m, Glm4MoeLiteTopkRouter) and m.num_group == m.topk_group == 1
            ]
            for module in routers:
                patch_module_forward(module, _glm4_musa_router)
            logger.info(f'Enabled MUSA single-group routing for {len(routers)} GLM-4 MoE Lite modules.')
        if rope and not qkv_layout:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteAttention
            count = sum(
                _patch_glm4_musa_rope(m, native=native) for m in model.modules()
                if isinstance(m, Glm4MoeLiteAttention) and getattr(m.config, 'rope_interleave', False))
            impl = 'torch_musa torch.rope (MLA)' if native else 'Triton interleaved RoPE'
            logger.info(f'Enabled {impl} for {count} GLM-4 MoE Lite modules.')
        return model


register_model(
    ModelMeta(
        LLMModelType.glm4_moe_lite,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.7-Flash', 'zai-org/GLM-4.7-Flash'),
            ], TemplateType.glm4_7),
        ],
        Glm4MoeLiteLoader,
        requires=['transformers>=5.0.0.dev'],
        architectures=['Glm4MoeLiteForCausalLM'],
    ))


class Glm4vMoeLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm4vMoeForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm4vMoeForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm4v_moe,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.5V', 'zai-org/GLM-4.5V'),
                Model('ZhipuAI/GLM-4.5V-FP8', 'zai-org/GLM-4.5V-FP8'),
            ]),
            ModelGroup([
                Model('ZhipuAI/GLM-4.6V', 'zai-org/GLM-4.6V'),
                Model('ZhipuAI/GLM-4.6V-FP8', 'zai-org/GLM-4.6V-FP8'),
            ],
                       requires=['transformers>=5.0.0.dev']),
        ],
        Glm4vMoeLoader,
        template=TemplateType.glm4_5v,
        model_arch=ModelArch.glm4v,
        architectures=['Glm4vMoeForConditionalGeneration'],
        requires=['transformers>=4.56'],
    ))


class GLMOCRLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import AutoModelForImageTextToText
        self.auto_model_cls = self.auto_model_cls or AutoModelForImageTextToText
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm_ocr,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-OCR', 'zai-org/GLM-OCR'),
            ]),
        ],
        GLMOCRLoader,
        template=TemplateType.glm_ocr,
        model_arch=ModelArch.glm4v,
        architectures=['GlmOcrForConditionalGeneration'],
        requires=['transformers>=5.0.1dev0'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm_moe_dsa,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-5', 'zai-org/GLM-5'),
            ], template=TemplateType.glm4_7),
            ModelGroup([
                Model('ZhipuAI/GLM-5.1', 'zai-org/GLM-5.1'),
                Model('ZhipuAI/GLM-5.1-FP8', 'ZhipuAI/GLM-5.1-FP8'),
            ],
                       template=TemplateType.glm5_1),
            ModelGroup([
                Model('ZhipuAI/GLM-5.2', 'ZhipuAI/GLM-5.2'),
                Model('ZhipuAI/GLM-5.2-FP8', 'ZhipuAI/GLM-5.2-FP8'),
            ],
                       template=TemplateType.glm5_2),
            ModelGroup([
                Model('ZhipuAI/GLM-5.3', 'zai-org/GLM-5.3'),
                Model('ZhipuAI/GLM-5.3-BF16', 'zai-org/GLM-5.3-BF16'),
            ],
                       template=TemplateType.glm5_3),
        ],
        architectures=['GlmMoeDsaForCausalLM'],
        requires=['transformers>=5.2.0'],
    ))


class Glm5NextLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm5NextForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm5NextForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm5_next,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-5.3-Flash', 'zai-org/GLM-5.3-Flash'),
                Model('ZhipuAI/GLM-5.3-Flash-BF16', 'zai-org/GLM-5.3-Flash-BF16'),
            ]),
        ],
        Glm5NextLoader,
        template=TemplateType.glm5_next,
        model_arch=ModelArch.glm4v,
        architectures=['Glm5NextForConditionalGeneration'],
        requires=['transformers>=5.16.0'],
        tags=['vision', 'video'],
    ))
