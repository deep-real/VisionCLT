import torch

from sae_lens.config import LanguageModelSAERunnerConfig, LoggingConfig
from sae_lens.saes.clt import JumpReLUTrainingCLTConfig

from sae_lens.training.vision_activations_store import VisionActivationsStore
from sae_lens.vision_clt_training_runner import VisionModelCLTTrainingRunner


if __name__ == "__main__":
    num_train_tokens = 250_000_000
    batch_size = 4096

    dataloader = VisionActivationsStore(
        imagenet_root="/path/to/your/ImageNet/root",
        model_name='openai/clip-vit-base-patch32',
        hook_name=[f"blocks.{layer}.hook_resid_mid" for layer in range(12)],
        hook_name_out=[f"blocks.{layer}.hook_mlp_out" for layer in range(12)],
        context_size=50,
        d_in=768,
        n_batches_in_buffer=64,
        total_training_tokens=num_train_tokens,
        store_batch_size=64,
        train_batch_size_tokens=batch_size,
        model_device=torch.device('cuda:0'),
    )

    total_training_steps = num_train_tokens // batch_size
    l0 = 3
    ef= 8
    cfg = LanguageModelSAERunnerConfig(
        model_name='openai/clip-vit-base-patch32',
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
            run_name=f"clip-vit-b32_clt_l0-{l0}_ef-{ef}",
            log_to_wandb=True,
            wandb_project="vision_clt",
            wandb_log_frequency=30,
            eval_every_n_wandb_logs=100,
        ),

        # Misc
        device='cuda:1',
        seed=42,
        n_checkpoints=0,
        checkpoint_path=f'output/clip-vit-b32_clt_l0-{l0}_ef-{ef}',
        dtype="float32",
        output_path=f'output/clip-vit-b32_clt_l0-{l0}_ef-{ef}',
    )
    VisionModelCLTTrainingRunner(cfg, dataloader).run()