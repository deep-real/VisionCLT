import json
import signal
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic

import torch
import wandb
from safetensors.torch import save_file
from simple_parsing import ArgumentParser
from transformer_lens.hook_points import HookedRootModule
from typing_extensions import deprecated

from sae_lens import logger
from sae_lens.config import LanguageModelSAERunnerConfig, LoggingConfig
from sae_lens.constants import (
    ACTIVATIONS_STORE_STATE_FILENAME,
    RUNNER_CFG_FILENAME,
    SPARSITY_FILENAME,
)
from sae_lens.evals import EvalConfig, run_evals
from sae_lens.load_model import load_model
from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAEConfig
from sae_lens.saes.gated_sae import GatedTrainingSAEConfig
from sae_lens.saes.jumprelu_sae import JumpReLUTrainingSAEConfig
from sae_lens.saes.sae import (
    T_TRAINING_SAE,
    T_TRAINING_SAE_CONFIG,
    TrainingSAE,
    TrainingSAEConfig,
)
from sae_lens.saes.clt import JumpReLUTrainingCLT, JumpReLUTrainingCLTConfig
from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
from sae_lens.saes.topk_sae import TopKTrainingSAEConfig
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.training.clt_trainer import CLTTrainer
from sae_lens.training.types import DataProvider

from tqdm import tqdm
from sae_lens.training.vision_activations_store import VisionActivationsStore


class InterruptedException(Exception):
    pass


def interrupt_callback(sig_num: Any, stack_frame: Any):  # noqa: ARG001
    raise InterruptedException()


class VisionModelCLTTrainingRunner:
    """
    Class to run the training of a Sparse Autoencoder (SAE) on a Vision model.
    """

    cfg: LanguageModelSAERunnerConfig[Any]
    sae: TrainingSAE[Any]
    dataloader: Any

    def __init__(
        self,
        cfg: LanguageModelSAERunnerConfig[T_TRAINING_SAE_CONFIG],
        dataloader: Any = None,
    ):
        self.cfg = cfg

        self.dataloader = dataloader

        self.sae = TrainingSAE.from_dict(
            TrainingSAEConfig.from_dict(
                self.cfg.get_training_sae_cfg_dict(),
            ).to_dict()
        )
        self.sae.to(self.cfg.device)

    def run(self):
        """
        Run the training of the SAE.
        """
        self._set_sae_metadata()
        if self.cfg.logger.log_to_wandb:
            wandb.init(
                project=self.cfg.logger.wandb_project,
                entity=self.cfg.logger.wandb_entity,
                config=self.cfg.to_dict(),
                name=self.cfg.logger.run_name,
                id=self.cfg.logger.wandb_id,
            )

        trainer = CLTTrainer(
            sae=self.sae,
            data_provider=iter(self.dataloader),
            save_checkpoint_fn=self.save_checkpoint,
            cfg=self.cfg.to_sae_trainer_config(),
        )

        self._compile_if_needed()
        sae = self.run_trainer_with_interruption_handling(trainer)

        if self.cfg.output_path is not None:
            self.save_final_sae(
                sae=sae,
                output_path=self.cfg.output_path,
                log_feature_sparsity=trainer.log_feature_sparsity,
            )

        if self.cfg.logger.log_to_wandb:
            wandb.finish()

        return sae

    def save_final_sae(
        self,
        sae: TrainingSAE[Any],
        output_path: str,
        log_feature_sparsity: torch.Tensor | None = None,
    ):
        base_output_path = Path(output_path)
        base_output_path.mkdir(exist_ok=True, parents=True)

        weights_path, cfg_path = sae.save_inference_model(str(base_output_path))

        sparsity_path = None
        if log_feature_sparsity is not None:
            sparsity_path = base_output_path / SPARSITY_FILENAME
            save_file({"sparsity": log_feature_sparsity}, sparsity_path)

        runner_config = self.cfg.to_dict()
        with open(base_output_path / RUNNER_CFG_FILENAME, "w") as f:
            json.dump(runner_config, f)

        if self.cfg.logger.log_to_wandb:
            self.cfg.logger.log(
                self,
                weights_path,
                cfg_path,
                sparsity_path=sparsity_path,
                wandb_aliases=["final_model"],
            )

    def _set_sae_metadata(self):
        self.sae.cfg.metadata.dataset_path = self.cfg.dataset_path
        self.sae.cfg.metadata.hook_name = self.cfg.hook_name
        self.sae.cfg.metadata.model_name = self.cfg.model_name
        self.sae.cfg.metadata.model_class_name = self.cfg.model_class_name
        self.sae.cfg.metadata.hook_head_index = self.cfg.hook_head_index
        self.sae.cfg.metadata.context_size = self.cfg.context_size
        self.sae.cfg.metadata.seqpos_slice = self.cfg.seqpos_slice
        self.sae.cfg.metadata.model_from_pretrained_kwargs = (
            self.cfg.model_from_pretrained_kwargs
        )
        self.sae.cfg.metadata.prepend_bos = self.cfg.prepend_bos
        self.sae.cfg.metadata.exclude_special_tokens = self.cfg.exclude_special_tokens
        self.sae.cfg.metadata.sequence_separator_token = (
            self.cfg.sequence_separator_token
        )
        self.sae.cfg.metadata.disable_concat_sequences = (
            self.cfg.disable_concat_sequences
        )

    def _compile_if_needed(self):
        # Compile model and SAE
        #  torch.compile can provide significant speedups (10-20% in testing)
        # using max-autotune gives the best speedups but:
        # (a) increases VRAM usage,
        # (b) can't be used on both SAE and LM (some issue with cudagraphs), and
        # (c) takes some time to compile
        # optimal settings seem to be:
        # use max-autotune on SAE and max-autotune-no-cudagraphs on LM
        # (also pylance seems to really hate this)
        if self.cfg.compile_sae:
            backend = "aot_eager" if self.cfg.device == "mps" else "inductor"

            self.sae.training_forward_pass = torch.compile(  # type: ignore
                self.sae.training_forward_pass,
                mode=self.cfg.sae_compilation_mode,
                backend=backend,
            )  # type: ignore

    def run_trainer_with_interruption_handling(
        self, trainer: CLTTrainer[TrainingSAE[TrainingSAEConfig], TrainingSAEConfig]
    ):
        try:
            # signal handlers (if preempted)
            signal.signal(signal.SIGINT, interrupt_callback)
            signal.signal(signal.SIGTERM, interrupt_callback)

            # train SAE
            sae = trainer.fit()

        except (KeyboardInterrupt, InterruptedException):
            if self.cfg.checkpoint_path is not None:
                logger.warning("interrupted, saving progress")
                checkpoint_path = Path(self.cfg.checkpoint_path) / str(
                    trainer.n_training_samples
                )
                self.save_checkpoint(checkpoint_path)
                logger.info("done saving")
            raise

        return sae

    def save_checkpoint(
        self,
        checkpoint_path: Path | None,
    ) -> None:
        if checkpoint_path is None:
            return

        runner_config = self.cfg.to_dict()
        with open(checkpoint_path / RUNNER_CFG_FILENAME, "w") as f:
            json.dump(runner_config, f)



if __name__ == "__main__":
    num_train_tokens = 30_000_000
    batch_size = 4096

    dataloader = VisionActivationsStore(
        imagenet_root="/path/to/your/ImageNet/root",
        model_name="google/vit-base-patch16-224",
        hook_name=[f"blocks.{layer}.hook_resid_mid" for layer in range(12)],
        hook_name_out=[f"blocks.{layer}.hook_mlp_out" for layer in range(12)],
        context_size=197,
        d_in=768,
        n_batches_in_buffer=64,
        total_training_tokens=num_train_tokens,
        store_batch_size=64,
        train_batch_size_tokens=batch_size,
        model_device=torch.device('cuda:0'),
    )

    total_training_steps = num_train_tokens // batch_size
    for l0 in [1, 2, 3, 4, 5, 6]:
        for ef in [2, 4, 8, 16]:
            cfg = LanguageModelSAERunnerConfig(
                model_name="google/vit-base-patch16-224",
                sae=JumpReLUTrainingCLTConfig(
                    num_layers=12,
                    l0_coefficient=l0, # Sparsity penalty coefficient
                    jumprelu_sparsity_loss_mode="tanh",
                    jumprelu_tanh_scale=4.0, # default value
                    jumprelu_bandwidth=1.0,
                    jumprelu_init_threshold=0.03,
                    pre_act_loss_coefficient=3e-5,
                    # Anthropic's settings assume normalized activations
                    normalize_activations="expected_average_only_in",
                    # Anthropic recommends using the full training steps for the warm-up
                    l0_warm_up_steps=total_training_steps,
                    d_in=768, # must match your hook point
                    d_sae=ef * 768,
                ),
                # Anthropic recommends decaying the LR for the final 20% of training
                lr_decay_steps=total_training_steps // 5,
                # Training Parameters
                training_tokens=num_train_tokens,
                lr=5e-5,
                lr_warm_up_steps=0,
                train_batch_size_tokens=batch_size,
                # WANDB
                logger=LoggingConfig(
                    run_name=f"vit-b16_clt_l0-{l0}_ef-{ef}",
                    log_to_wandb=True,
                    wandb_project="clt_sweep",
                    wandb_log_frequency=30,
                    eval_every_n_wandb_logs=100,
                ),

                # Misc
                device='cuda:1',
                seed=42,
                n_checkpoints=0,
                checkpoint_path=f'sweep/vit-b16_clt_l0-{l0}_ef-{ef}',
                dtype="float32",
                output_path=f'sweep/vit-b16_clt_l0-{l0}_ef-{ef}',
            )
            VisionModelCLTTrainingRunner(cfg, dataloader).run()