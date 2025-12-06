# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import TYPE_CHECKING, Optional

import copy
import os
import gc
import json
import dataclasses

from tqdm import tqdm
import torch
import torch.nn.functional as F
from datasets import Dataset
from accelerate import Accelerator
from accelerate.utils import DistributedType
from accelerate.state import AcceleratorState
from transformers.integrations import is_deepspeed_zero3_enabled
from torch import nn

from ...data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ...extras.misc import calculate_tps
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CustomSeq2SeqTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)


def run_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction

    data_collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model if not training_args.predict_with_generate else None,
        pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
        label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
        block_diag_attn=model_args.block_diag_attn,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
        **tokenizer_module,
    )

    # Metric utils
    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # Keyword arguments for `model.generate`
    gen_kwargs = generating_args.to_dict(obey_generation_config=True)
    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    # Initialize our Trainer
    trainer = CustomSeq2SeqTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=data_collator,
        callbacks=callbacks,
        gen_kwargs=gen_kwargs,
        **dataset_module,
        **tokenizer_module,
        **metric_module,
    )

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if finetuning_args.include_effective_tokens_per_second:
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="sft"
            )

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(training_args.output_dir, keys=keys)

    if training_args.predict_with_generate:
        tokenizer.padding_side = "left"  # use left-padding in generation

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        logger.warning_rank0_once("Batch generation can be very slow. Consider using `scripts/vllm_infer.py` instead.")
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results, generating_args.skip_special_tokens)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)


class ReusableCustomSeq2SeqTrainer(CustomSeq2SeqTrainer):
    def create_accelerator_and_postprocess(self):
        if AcceleratorState._shared_state:
            # Accelerator already exists, reuse it
            self.accelerator = Accelerator()
            self.is_deepspeed_enabled = self.accelerator.distributed_type == DistributedType.DEEPSPEED
            self.is_fsdp_enabled = self.accelerator.distributed_type == DistributedType.FSDP
            # Manually set is_tp_enabled as it is required by Trainer but not set when skipping super().create_accelerator_and_postprocess()
            self.is_tp_enabled = False
        else:
            # Initialize new Accelerator
            super().create_accelerator_and_postprocess()


class IterativeTrainer(ReusableCustomSeq2SeqTrainer):
    def __init__(self, p0_model, q_model, loss_type="forward", base_q_weight=0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.p0_model = p0_model
        self.q_model = q_model
        self.loss_type = loss_type
        self.base_q_weight = base_q_weight
        self.target_type_geome_or_arith_mean = kwargs['finetuning_args'].target_type_geome_or_arith_mean
        # Freeze teachers
        self.p0_model.eval()
        self.q_model.eval()
        for p in self.p0_model.parameters():
            p.requires_grad = False
        for p in self.q_model.parameters():
            p.requires_grad = False

    def training_step(self, *args, **kwargs):
        loss = super().training_step(*args, **kwargs)
        torch.cuda.empty_cache()
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss_fct = nn.KLDivLoss(reduction="none")
        
        # Standard forward
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Teacher forwards
        with torch.no_grad():
            # We assume inputs are compatible
            outputs_p0 = self.p0_model(**inputs)
            logits_p0 = outputs_p0.logits
            # del outputs_p0
            
            outputs_q = self.q_model(**inputs)
            logits_q = outputs_q.logits
            # del outputs_q
            
        # Shift for CausalLM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_logits_p0 = logits_p0[..., :-1, :].contiguous()
        # del logits_p0
        shift_logits_q = logits_q[..., :-1, :].contiguous()
        # del logits_q
        
        # Calculate probs
        # Use float32 for numerical stability
        log_p0 = F.log_softmax(shift_logits_p0.to(torch.float32), dim=-1)
        del shift_logits_p0
        log_q = F.log_softmax(shift_logits_q.to(torch.float32), dim=-1)
        del shift_logits_q
        
        probs_p0 = torch.exp(log_p0)
        probs_q = torch.exp(log_q)
        
        shift_labels = inputs['input_ids'][:, 1:].contiguous()
        # Handle IGNORE_INDEX for gather
        safe_labels = shift_labels.clone()
        safe_labels[safe_labels == IGNORE_INDEX] = 0

        p0_gt = torch.gather(probs_p0, -1, safe_labels.unsqueeze(-1))
        q_gt = torch.gather(probs_q, -1, safe_labels.unsqueeze(-1))
        
        prior_q = self.base_q_weight
        prior_p0 = 1.0 - prior_q
        
        weighted_q = prior_q * q_gt
        weighted_p0 = prior_p0 * p0_gt
        
        q_weight = weighted_q / (weighted_q + weighted_p0 + 1e-10)
        
        # Soft labels: log p* = (1-w) log p0 + w log q
        
        if self.target_type_geome_or_arith_mean == 'geome':
            # 几何平均
            target_log_probs = (1.0 - q_weight) * log_p0 + q_weight * log_q
            target_probs = torch.exp(target_log_probs)
        elif self.target_type_geome_or_arith_mean == 'arith':
            # 算术平均
            target_probs = (1.0 - q_weight) * probs_p0 + q_weight * probs_q
            target_log_probs = torch.log(target_probs + 1e-10)
        
        del log_p0, log_q, probs_p0, probs_q, q_weight
        
        log_probs_model = F.log_softmax(shift_logits.to(torch.float32), dim=-1)
    
        if self.loss_type == "forward":
            loss = loss_fct(log_probs_model, target_probs).sum(dim=-1)
        elif self.loss_type == "reverse":
            probs_model = torch.exp(log_probs_model)
            loss = loss_fct(target_log_probs, probs_model).sum(dim=-1)
        elif self.loss_type == "both":
            probs_model = torch.exp(log_probs_model)
            loss_fwd = loss_fct(log_probs_model, target_probs).sum(dim=-1)
            loss_rev = loss_fct(target_log_probs, probs_model).sum(dim=-1)
            loss = 0.5 * (loss_fwd + loss_rev)

        # Masking
        labels = inputs.get("labels")
        if labels is not None:
            shift_labels_mask = labels[..., 1:].contiguous()
            mask = (shift_labels_mask != IGNORE_INDEX)
            loss = (loss * mask).sum() / (mask.sum() + 1e-10)
        else:
            loss = loss.mean()
        
        # loss = loss.mean()
        
        return (loss, outputs) if return_outputs else loss


def run_iterative_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    # 1. Load Tokenizer and Template
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
     
    n_outer = finetuning_args.n_outer
    base_q_weight = finetuning_args.base_q_weight
    loss_type = finetuning_args.loss_type
    p_lr = finetuning_args.p_learning_rate
    sft_lr = finetuning_args.q_learning_rate
    
    # Keyword arguments for `model.generate`
    gen_kwargs = generating_args.to_dict(obey_generation_config=True)
    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    work_dir = training_args.output_dir

    # Helper to get trainer args
    def get_train_args(output_dir, learning_rate=None, epoch=None, per_device_train_batch_size=None):
        args = copy.deepcopy(training_args)
        args.output_dir = output_dir
        # Force num_workers to 0 to avoid SIGBUS in container environments when multiple models are loaded
        args.dataloader_num_workers = 0
        if learning_rate is not None:
            args.learning_rate = learning_rate
        if epoch is not None:
            args.num_train_epochs = epoch
        if per_device_train_batch_size is not None:
            args.per_device_train_batch_size = per_device_train_batch_size
        return args

    # Load ref_model (p0) once, as a dense model
    logger.info('======'*10)
    logger.info("Loading reference model (p0)...")
    if is_deepspeed_zero3_enabled():
        from unittest.mock import patch
        # Patch is_deepspeed_zero3_enabled to False to fool transformers
        # This ensures the model is loaded as a standard dense model, avoiding ZeRO-3 partitioning
        with patch("transformers.integrations.is_deepspeed_zero3_enabled", return_value=False), \
             patch("transformers.modeling_utils.is_deepspeed_zero3_enabled", return_value=False):
            ref_model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
    else:
        ref_model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
    logger.info('======'*10)

    # Manually move to device
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    ref_model.eval()
    # Keep on CPU initially to save VRAM for Step 1
    ref_model.to("cpu")
    
    # Determine iteration range (support for single-iteration runs via ENV)
    iter_start = 0
    iter_end = n_outer
    if os.environ.get("ITERATION_STEP") is not None:
        try:
            iter_step = int(os.environ.get("ITERATION_STEP"))
            iter_start = iter_step
            iter_end = iter_step + 1
            logger.info(f"--- Running Single Iteration {iter_step} (controlled by ENV) ---")
        except ValueError:
            logger.warning("Invalid ITERATION_STEP environment variable. Running full loop.")

    # Loop
    for i in range(iter_start, iter_end):
        if os.environ.get("ITERATION_STEP") is None:
            logger.info(f"--- Outer Loop {i+1}/{n_outer} ---")

        # Step 1: Train q = sft(p, D)
        logger.info("=="*20)
        logger.info("Step 1: Training q from p on D")

        sft_model_args = copy.deepcopy(model_args)
        if i != 0:
            sft_model_args.model_name_or_path = os.path.join(work_dir, f"sft_current/{i-1}")

        sft_model = load_model(tokenizer, sft_model_args, finetuning_args, training_args.do_train)
        
        data_collator_sft = SFTDataCollatorWith4DAttentionMask(
            template=template,
            model=sft_model if not training_args.predict_with_generate else None,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(sft_model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        
        # Metric utils
        metric_module_sft = {}
        if training_args.predict_with_generate:
            metric_module_sft["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
        elif finetuning_args.compute_accuracy:
            metric_module_sft["compute_metrics"] = ComputeAccuracy()
            metric_module_sft["preprocess_logits_for_metrics"] = eval_logit_processor

        sft_save_path = os.path.join(work_dir, f"sft_current/{i}")
        
        # if i != 0:
        #     tmp = int(training_args.per_device_train_batch_size / 2)
        #     if tmp < 1:
        #         tmp = 1
        #     training_args.per_device_train_batch_size = tmp
        
        trainer_sft = CustomSeq2SeqTrainer(
            model=sft_model,
            args=get_train_args(
                sft_save_path
                , learning_rate=sft_lr
                , epoch=finetuning_args.sft_num_train_epochs_per_outer
                , per_device_train_batch_size=training_args.per_device_train_batch_size),
            finetuning_args=finetuning_args,
            data_collator=data_collator_sft,
            callbacks=callbacks,
            gen_kwargs=gen_kwargs,
            **dataset_module,
            **tokenizer_module,
            **metric_module_sft,
        )
        
        train_sft_result = trainer_sft.train()
        trainer_sft.save_model(output_dir=sft_save_path)
        
        trainer_sft.log_metrics("train", train_sft_result.metrics)
        trainer_sft.save_metrics("train", train_sft_result.metrics)
        trainer_sft.save_state()
        if trainer_sft.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(sft_save_path, keys=keys)

        # Ensure model is fully saved before loading in next step
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Clean up Step 1
        # Explicitly break references to avoid leaks
        # 1. Clear optimizer states (holds momentum buffers on GPU)
        if hasattr(trainer_sft, "optimizer") and trainer_sft.optimizer is not None:
            trainer_sft.optimizer.zero_grad(set_to_none=True)
            for param_group in trainer_sft.optimizer.param_groups:
                for param in param_group["params"]:
                    if param.grad is not None:
                        param.grad = None
            trainer_sft.optimizer = None
        
        # 2. Clear lr_scheduler
        if hasattr(trainer_sft, "lr_scheduler"):
            trainer_sft.lr_scheduler = None
            
        # 3. Clear accelerator's internal state
        if hasattr(trainer_sft, "accelerator") and trainer_sft.accelerator is not None:
            # Free the accelerator's model reference
            if hasattr(trainer_sft.accelerator, "_models"):
                trainer_sft.accelerator._models.clear()
            if hasattr(trainer_sft.accelerator, "_optimizers"):
                trainer_sft.accelerator._optimizers.clear()
            if hasattr(trainer_sft.accelerator, "_schedulers"):
                trainer_sft.accelerator._schedulers.clear()
        
        # 4. Clear model and data_collator
        if hasattr(trainer_sft, "model"):
            trainer_sft.model = None
        if hasattr(trainer_sft, "model_wrapped"):
            trainer_sft.model_wrapped = None
        if hasattr(trainer_sft, "data_collator"):
            trainer_sft.data_collator = None
        
        # 5. Clear dataloader (may hold references)
        if hasattr(trainer_sft, "train_dataloader"):
            trainer_sft.train_dataloader = None
        if hasattr(trainer_sft, "_train_dataloader"):
            trainer_sft._train_dataloader = None
            
        del sft_model, trainer_sft, data_collator_sft
        
        # 6. Force garbage collection multiple times
        for _ in range(3):
            gc.collect()
        
        # 7. Synchronize and clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            # Reset peak memory stats for debugging
            torch.cuda.reset_peak_memory_stats()

        # Step 2: Prepare Teachers (p0 and q)
        logger.info("=="*20)
        logger.info("Step 2: Preparing teachers (p0 and q)")
        
        # Move p0 (ref_model) to GPU for Step 3
        logger.info("Moving ref_model (p0) to GPU...")
        ref_model.to(device)
        
        # Load q (sft_model) for inference
        # We use the same hack to load it as a dense model to avoid ZeRO-3 partitioning issues during inference
        logger.info('===***===***'*10)
        logger.info(f"Loading sft_model (q) from {sft_save_path}...")
        q_model_args = copy.deepcopy(model_args)
        q_model_args.model_name_or_path = sft_save_path
        
        if is_deepspeed_zero3_enabled():
            from unittest.mock import patch
            with patch("transformers.integrations.is_deepspeed_zero3_enabled", return_value=False), \
                 patch("transformers.modeling_utils.is_deepspeed_zero3_enabled", return_value=False):
                q_model = load_model(tokenizer, q_model_args, finetuning_args, is_trainable=False)
        else:
            q_model = load_model(tokenizer, q_model_args, finetuning_args, is_trainable=False)
            
        q_model.to(device)
        q_model.eval()

        # Step 3: Train p_next from p on D using p0 and q (Online KD)
        logger.info("=="*20)
        logger.info("Step 3: Training p_next on D with soft labels")

        # Load p_next (student)
        # Initialize from p_current (previous iteration) or model_args (first iteration)
        p_model_args = copy.deepcopy(model_args)
        if i != 0:
            p_model_args.model_name_or_path = os.path.join(work_dir, f"p_current/{i-1}")
            
        p_model = load_model(tokenizer, p_model_args, finetuning_args, training_args.do_train)
        
        p_save_path = os.path.join(work_dir, f"p_current/{i}")
        
        # Create new data collator for p_model to avoid holding reference to sft_model
        data_collator_p = SFTDataCollatorWith4DAttentionMask(
            template=template,
            model=p_model if not training_args.predict_with_generate else None,
            pad_to_multiple_of=8 if training_args.do_train else None,
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(p_model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        
        # if i != 0:
        #     tmp = int(finetuning_args.stage2_per_device_train_batch_size / 2)
        #     if tmp < 1:
        #         tmp = 1
        #     finetuning_args.stage2_per_device_train_batch_size = tmp
            
        trainer_next = IterativeTrainer(
            p0_model=ref_model,
            q_model=q_model,
            model=p_model,
            loss_type=loss_type,
            base_q_weight=base_q_weight,
            args=get_train_args(
                p_save_path
                , learning_rate=p_lr
                , epoch=finetuning_args.p_num_train_epochs_per_outer
                , per_device_train_batch_size=finetuning_args.stage2_per_device_train_batch_size
                ),
            finetuning_args=finetuning_args,
            data_collator=data_collator_p,
            callbacks=callbacks,
            gen_kwargs=gen_kwargs,
            **dataset_module,
            **tokenizer_module,
            **metric_module_sft,
        )
        
        train_next_result = trainer_next.train()
        trainer_next.save_model(output_dir=p_save_path)
        
        trainer_next.log_metrics("train", train_next_result.metrics)
        trainer_next.save_metrics("train", train_next_result.metrics)
        trainer_next.save_state()
        
        if trainer_next.is_world_process_zero() and finetuning_args.plot_loss:
             plot_loss(p_save_path, keys=["loss"])

        # Clean up Step 3
        # Explicitly break references
        # 1. Clear optimizer states
        if hasattr(trainer_next, "optimizer") and trainer_next.optimizer is not None:
            trainer_next.optimizer.zero_grad(set_to_none=True)
            for param_group in trainer_next.optimizer.param_groups:
                for param in param_group["params"]:
                    if param.grad is not None:
                        param.grad = None
            trainer_next.optimizer = None
        
        # 2. Clear lr_scheduler
        if hasattr(trainer_next, "lr_scheduler"):
            trainer_next.lr_scheduler = None
            
        # 3. Clear accelerator's internal state
        if hasattr(trainer_next, "accelerator") and trainer_next.accelerator is not None:
            if hasattr(trainer_next.accelerator, "_models"):
                trainer_next.accelerator._models.clear()
            if hasattr(trainer_next.accelerator, "_optimizers"):
                trainer_next.accelerator._optimizers.clear()
            if hasattr(trainer_next.accelerator, "_schedulers"):
                trainer_next.accelerator._schedulers.clear()
        
        # 4. Clear teacher models references in trainer
        trainer_next.p0_model = None
        trainer_next.q_model = None
        
        # 5. Clear model references
        if hasattr(trainer_next, "model"):
            trainer_next.model = None
        if hasattr(trainer_next, "model_wrapped"):
            trainer_next.model_wrapped = None
        if hasattr(trainer_next, "data_collator"):
            trainer_next.data_collator = None
            
        # 6. Clear dataloader
        if hasattr(trainer_next, "train_dataloader"):
            trainer_next.train_dataloader = None
        if hasattr(trainer_next, "_train_dataloader"):
            trainer_next._train_dataloader = None
            
        del q_model, p_model, trainer_next, data_collator_p
        
        # Move ref_model back to CPU to save VRAM for next Step 1
        logger.info("Moving ref_model (p0) back to CPU...")
        ref_model.to("cpu")
        
        # 7. Force garbage collection multiple times
        for _ in range(3):
            gc.collect()
        
        # 8. Synchronize and clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # Log memory usage for debugging
            logger.info(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            logger.info(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        
        # 9. Reset Accelerator state to prevent accumulation across iterations
        # This is critical for preventing memory leaks in the Accelerator singleton
        # cleanup_accelerator_state()
        
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

# ''''''
