#!/usr/bin/env python3
"""
Comprehensive training script for Q1 journal paper benchmarking.

This script trains all 19 models (9 base + 10 Mamba-enhanced) with multiple
Mamba variants for systematic comparison.

Usage:
    # Train all models with all Mamba variants
    python scripts/train_all_models.py --data_dir ./data/CAMUS
    
    # Train only base models
    python scripts/train_all_models.py --base_only --data_dir ./data/CAMUS
    
    # Train only Mamba-enhanced models
    python scripts/train_all_models.py --mamba_only --data_dir ./data/CAMUS
    
    # Train specific models
    python scripts/train_all_models.py --models unet_v1 mamba_unet_v1 --data_dir ./data/CAMUS
    
    # Resume from a specific model
    python scripts/train_all_models.py --resume_from mamba_unet_v2 --data_dir ./data/CAMUS

Author: Research Team
Date: 2025
"""

import argparse
import sys
import os
import json
import time
import gc
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from data import CAMUSDataset, get_transforms
from models import get_model, list_models
from training import Trainer, TrainingConfig, CombinedLoss
from training.callbacks import EarlyStopping, ModelCheckpoint, TensorBoardLogger, CSVLogger
from metrics import SegmentationMetrics, EfficiencyBenchmark
from utils import set_seed, pin_determinism, get_device


def cleanup_gpu_memory():
    """Aggressively clean up GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # Reset memory stats for accurate tracking
        torch.cuda.reset_peak_memory_stats()


# Measured peak allocation at batch 8, 256 px, AMP, in GiB. Only models that
# exceed a common card need an entry; everything else fits anywhere.
PEAK_GIB_AT_BATCH8 = {
    'dense_context_unet': 18.9,
    'mamba_dense_context_unet': 18.9,
}


def _micro_batch_for(model_name: str, batch_size: int = 8) -> Optional[int]:
    """Micro-batch size this model needs on THIS card, or None if it fits.

    Returns None whenever the GPU can hold the full batch, so a card with room
    trains the model as specified and only a card without one falls back to
    gradient accumulation. The 0.85 factor leaves headroom for the CUDA context,
    fragmentation, and whatever else shares the device.
    """
    need = PEAK_GIB_AT_BATCH8.get(model_name)
    if not need:
        return None
    if not torch.cuda.is_available():
        return 2
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if need <= total_gib * 0.85:
        return None
    # Largest power-of-two divisor of batch_size that is projected to fit.
    per_sample = need / batch_size
    for mb in (4, 2, 1):
        if batch_size % mb == 0 and per_sample * mb <= total_gib * 0.85:
            return mb
    return 1


def get_model_training_overrides(model_name: str) -> Dict[str, Any]:
    """
    Get model-specific training parameter overrides.

    Transformer-based models need warmup to avoid training collapse.
    Pretrained-backbone models benefit from warmup to stabilize fine-tuning.

    Returns:
        Dict of TrainingConfig overrides for this model.
    """
    overrides = {}

    # Models that cannot hold the canonical batch on a small card. The effective
    # batch stays 8 via gradient accumulation; only the micro-batch actually
    # resident on the GPU is smaller.
    #
    # This is a concession to hardware, not a design choice: it makes BatchNorm
    # see `micro_batch` samples where the specification says 8. So it applies
    # only when the card genuinely cannot hold the full batch. Running it on a
    # GPU with room to spare would put a deviation in the results that nothing
    # required -- and would make the same model behave differently on different
    # machines, which is the class of confound this revision exists to remove.
    micro = _micro_batch_for(model_name)
    if micro:
        overrides['micro_batch'] = micro

    # Pure transformer models — need warmup + lower LR + grad clipping
    # (prior 5e-4 caused NaN divergence at epoch ~9-13 across all SSM variants)
    if model_name in ('swin_unet', 'mamba_swin_unet'):
        overrides['scheduler'] = 'warmup_cosine'
        overrides['warmup_epochs'] = 10
        overrides['learning_rate'] = 1e-4
        overrides['max_grad_norm'] = 1.0

    # Hybrid transformer models — need warmup + grad clipping
    elif model_name in ('transunet', 'mamba_transunet'):
        overrides['scheduler'] = 'warmup_cosine'
        overrides['warmup_epochs'] = 10
        overrides['max_grad_norm'] = 1.0

    # Pretrained backbone models — short warmup + grad clip for stable fine-tuning
    # (grad clipping helps Mamba variants with pretrained encoders, e.g. VMamba UNet-ResNet)
    elif model_name in ('deeplab_v3', 'mamba_deeplab',
                         'unet_resnet', 'mamba_unet_resnet',
                         'fpn', 'mamba_fpn'):
        overrides['scheduler'] = 'warmup_cosine'
        overrides['warmup_epochs'] = 5
        overrides['max_grad_norm'] = 1.0

    # Small dense models — need warmup + gradient clipping to avoid loss explosion
    elif model_name in ('dense_context_unet', 'mamba_dense_context_unet'):
        overrides['scheduler'] = 'warmup_cosine'
        overrides['warmup_epochs'] = 10
        overrides['max_grad_norm'] = 1.0

    return overrides


def check_mamba_installation():
    """Check if mamba-ssm is properly installed for fast training."""
    print("\n" + "="*70)
    print("CHECKING MAMBA-SSM INSTALLATION")
    print("="*70)
    
    try:
        # Check if mamba_ssm is available
        try:
            import mamba_ssm
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            print("✓ mamba-ssm is installed with CUDA kernels")
            mamba_available = True
        except ImportError:
            print("✗ mamba-ssm NOT installed or CUDA kernels unavailable")
            mamba_available = False
        
        # Check our MambaBlock
        from models.modules import MambaBlock
        test_block = MambaBlock(dim=64, d_state=16)
        
        if test_block.use_fast_path:
            print("✓ Fast CUDA kernels will be used (100-1000x faster)")
        else:
            print("\n" + "!"*70)
            print("⚠️  WARNING: SLOW PYTHON IMPLEMENTATION WILL BE USED!")
            print("!"*70)
            print("\nThis will cause EXTREME slowdown (~100-1000x slower)!")
            print("Expected time per batch: 40+ minutes instead of 1-2 seconds!")
            print("\nTo fix, install mamba-ssm:")
            print("  pip install mamba-ssm")
            print("\nOr from source:")
            print("  pip install git+https://github.com/state-spaces/mamba.git")
            print("\nPress Ctrl+C to cancel, or wait 10 seconds to continue anyway...")
            print("!"*70 + "\n")
            
            import time
            for i in range(10, 0, -1):
                print(f"  Continuing in {i}...", end='\r')
                time.sleep(1)
            print("\n")
        
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"Warning: Could not check mamba installation: {e}")
        print("="*70 + "\n")


# ============================================================================
# Model Definitions
# ============================================================================

BASE_MODELS = [
    'unet_v1',
    'unet_v2', 
    'unet_resnet',
    'deeplab_v3',
    'nnunet',
    'dense_context_unet',
    'swin_unet',
    'transunet',
    'fpn',
]

MAMBA_MODELS = [
    'mamba_unet_v1',
    'mamba_unet_v2',
    'mamba_unet_resnet',
    'mamba_deeplab',
    'mamba_nnunet',
    'mamba_dense_context_unet',
    'mamba_swin_unet',
    'mamba_transunet',
    'mamba_fpn',
    'pure_mamba_unet',
]

MAMBA_VARIANTS = ['mamba', 'mamba2', 'vmamba']

# Models requiring specific input sizes
SWIN_MODELS = ['swin_unet', 'mamba_swin_unet']  # Require 224x224

# Model + Mamba-variant combinations that are architecturally incompatible
# and should be skipped during training. Reason documented for paper.
# SSM positions each architecture actually exposes. These differ because the
# architectures differ: DeepLabV3+ has no skip stage worth speaking of, FPN has
# a neck the U-Nets do not, and Swin's decoder is a stack of the same block type
# as its encoder. A uniform four-position factorial is therefore not available,
# and the ablation is ragged by construction -- which is a fact about the model
# zoo, not a shortcut.
#
# pure_mamba_unet is absent on purpose: it is all-SSM, so there is no non-SSM
# fallback to ablate to and every arm would be the same model.
POSITION_SETS = {
    'mamba_unet_v1':            ('encoder', 'skip', 'bottleneck'),
    'mamba_unet_v2':            ('encoder', 'skip', 'bottleneck'),
    'mamba_unet_resnet':        ('encoder', 'skip', 'bottleneck'),
    'mamba_nnunet':             ('encoder', 'skip', 'bottleneck'),
    'mamba_dense_context_unet': ('encoder', 'skip', 'bottleneck'),
    'mamba_transunet':          ('encoder', 'skip', 'bottleneck'),
    'mamba_deeplab':            ('bottleneck', 'decoder'),
    'mamba_swin_unet':          ('encoder', 'decoder', 'bottleneck'),
    'mamba_fpn':                ('skip', 'neck', 'bottleneck', 'decoder'),
}


def position_arms(model_name):
    """Yield ``(label, kwargs)`` for one model's ablation arms.

    One arm per single position, plus an all-off arm. The all-on arm is the
    existing trained model and is not re-emitted.
    """
    positions = POSITION_SETS.get(model_name)
    if not positions:
        return
    for p in positions:
        yield (f'pos-{p}',
               {f'mamba_in_{q}': (q == p) for q in positions})
    yield ('pos-none', {f'mamba_in_{q}': False for q in positions})


INCOMPATIBLE_COMBINATIONS = {
    # VMamba's 4-directional cross-scan combined with DenseContextUNet's dense
    # skip concatenations produces a >12 GiB activation spike in the SSM backward
    # pass, exceeding single-GPU memory even at batch size 4. Reported as an
    # architectural limitation rather than retried with reduced capacity.
    ('mamba_dense_context_unet', 'vmamba'),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train all models for Q1 journal paper benchmarking',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model selection
    parser.add_argument('--models', nargs='+', type=str, default=None,
                        help='Specific models to train (overrides --base_only/--mamba_only)')
    parser.add_argument('--base_only', action='store_true',
                        help='Train only base models (no Mamba)')
    parser.add_argument('--mamba_only', action='store_true',
                        help='Train only Mamba-enhanced models')
    parser.add_argument('--mamba_variants', nargs='+', type=str, 
                        default=['mamba'],
                        choices=MAMBA_VARIANTS,
                        help='Mamba variants to test for Mamba models (default: mamba only - fully optimized)')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Resume training from this model (skip models before it)')
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to CAMUS dataset')
    parser.add_argument('--img_size', type=int, default=256,
                        help='Input image size (Swin models will use 224)')
    parser.add_argument('--include_sequences', action='store_true',
                        help='Include half-sequence frames for more training data')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adamw',
                        choices=['adam', 'adamw', 'sgd'],
                        help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'poly', 'step', 'warmup_cosine'],
                        help='LR scheduler')
    parser.add_argument('--early_stopping', type=int, default=20,
                        help='Early stopping patience (0 to disable)')
    
    # Loss
    parser.add_argument('--dice_weight', type=float, default=1.0,
                        help='Dice loss weight')
    parser.add_argument('--ce_weight', type=float, default=1.0,
                        help='Cross entropy loss weight')
    
    # Cross-validation
    parser.add_argument('--cross_val', action='store_true',
                        help='Run 5-fold cross-validation')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='Number of cross-validation folds')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./results/benchmark',
                        help='Base output directory')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name (auto-generated if not provided)')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--mixed_precision', action='store_true',
                        help='Use automatic mixed precision training')
    parser.add_argument('--amp_dtype', type=str, default='float16',
                        choices=['float16', 'bfloat16'],
                        help='Mixed-precision type. float16 (default) is what '
                             'every canonical session uses. bfloat16 has fp32 '
                             'range and cannot overflow; it exists for models '
                             'that go NaN under float16 (the widened '
                             'DenseContextU-Net and FPN controls). Recorded in '
                             'each results.json, so the deviation is visible.')
    parser.add_argument('--pin', type=str, default='off',
                        choices=['full', 'cudnn', 'tf32', 'algos', 'off'],
                        help='Pin arithmetic precision and algorithm choice. '
                             '"full" is the canonical setting for every session '
                             'that must be comparable to the EF tables: it '
                             'disables TF32, which moved FPN-UNet EF by 0.88 '
                             'points -- more than the gaps between adjacent '
                             'architectures. The other modes exist to ablate a '
                             'single flag. Default "off" preserves the '
                             'behaviour of the sessions already on disk.')
    
    # Parameter-matched baselines (for fair comparison)
    parser.add_argument('--param_matched', action='store_true',
                        help='Also train wider base models matching Mamba param counts')
    parser.add_argument('--wide_only', action='store_true',
                        help='With --param_matched, train ONLY the *_wide '
                             'controls; the base models come from the '
                             'canonical session')
    parser.add_argument('--param_config', type=str, default=None,
                        help='JSON file from param_match.py with base_features per model')

    # SSM position ablation (Paper 2, prediction P1)
    parser.add_argument('--position_ablation', action='store_true',
                        help='Train one arm per single SSM position, plus a '
                             'no-SSM arm, for every model in POSITION_SETS')
    parser.add_argument('--position_models', nargs='*', default=None,
                        help='Restrict the position ablation to these models '
                             '(default: every model in POSITION_SETS)')
    parser.add_argument('--position_only', action='store_true',
                        help='With --position_ablation, train ONLY the ablation '
                             'arms -- no base models and no all-on SSM models, '
                             'which the canonical and SSM sessions already have')
    parser.add_argument('--base_features', type=int, default=None,
                        help='Override base_features for all models (for manual matching)')

    # Concurrency. A single training job at batch 8 / 256 px uses a small
    # fraction of a large GPU -- the models are tiny and the wall time is kernel
    # launch and dataloading, not arithmetic. Sharding runs several of them side
    # by side on one card, which is the only way a big GPU helps here: raising
    # the batch size would help utilisation and would also reintroduce the exact
    # confound this revision removes. Each shard takes every Nth model of the
    # SAME plan, so the arms, wide controls and variants are split without any
    # of them being enumerated twice.
    parser.add_argument('--num_shards', type=int, default=1,
                        help='Split the training plan across this many processes')
    parser.add_argument('--shard', type=int, default=0,
                        help='Which shard this process trains (0-indexed)')
    parser.add_argument('--resume', action='store_true',
                        help='Skip models whose results.json exists and continue '
                             'an interrupted model from its last.pth. Safe to '
                             'pass on a first run.')
    parser.add_argument('--resume_every', type=int, default=5,
                        help='With --resume, write last.pth every N epochs '
                             '(the most an interruption can cost)')
    parser.add_argument('--checkpoint_every', type=int, default=10,
                        help='Periodic checkpoint_epoch_N.pth; 0 disables. '
                             'Nothing downstream reads these, and each holds '
                             'full optimizer state, so on Drive they are pure '
                             'cost once --resume is on.')
    parser.add_argument('--merge_shards', action='store_true',
                        help='Do not train: merge all_results_shard*.json in '
                             'the experiment directory into all_results.json')

    # Debugging
    parser.add_argument('--dry_run', action='store_true',
                        help='Print training plan without executing')
    parser.add_argument('--skip_benchmark', action='store_true',
                        help='Skip efficiency benchmarking after training')
    
    return parser.parse_args()


def _load_param_config(args) -> Dict[str, Dict[str, Any]]:
    """Load parameter-matched override kwargs from JSON config.

    Returns a mapping ``{base_model_name: override_kwargs_dict}``. Models that
    need no widened control -- because their Mamba variant adds under
    ``MIN_INCREASE_PCT_FOR_CONTROL`` parameters, as nnU-Net (-1.9%),
    DeepLabV3+ (+4.1%) and UNet-ResNet (+11.1%) do -- are excluded by
    ``param_match.py`` itself, so they simply don't appear here.

    Supports both the new schema (``override_kwargs`` dict per entry) and the
    legacy schema (``base_features`` int) for back-compat with old configs.
    """
    if not args.param_config:
        return {}
    with open(args.param_config) as f:
        config = json.load(f)

    out: Dict[str, Dict[str, Any]] = {}
    for m in config.get('param_matched_training', []):
        if 'override_kwargs' in m and m['override_kwargs']:
            out[m['model']] = dict(m['override_kwargs'])
        elif 'base_features' in m and m['base_features']:
            # Legacy schema
            out[m['model']] = {'base_features': int(m['base_features'])}
    return out


def get_models_to_train(args) -> List[Dict[str, Any]]:
    """
    Get list of models to train with their configurations.

    Returns:
        List of dicts with 'name', 'mamba_type', 'display_name', and optional 'base_features' keys
    """
    models = []

    if args.models:
        # Specific models requested
        model_names = args.models
    elif args.base_only:
        model_names = BASE_MODELS
    elif args.mamba_only:
        model_names = MAMBA_MODELS
    else:
        # All models
        model_names = BASE_MODELS + MAMBA_MODELS

    for model_name in model_names:
        extra_kwargs = {}
        if args.base_features:
            extra_kwargs['base_features'] = args.base_features

        if model_name in MAMBA_MODELS:
            # Add each Mamba variant, skipping architecturally incompatible combos
            for mamba_type in args.mamba_variants:
                if (model_name, mamba_type) in INCOMPATIBLE_COMBINATIONS:
                    print(
                        f"[SKIP] {model_name} + {mamba_type}: architecturally "
                        f"incompatible (see INCOMPATIBLE_COMBINATIONS)."
                    )
                    continue
                models.append({
                    'name': model_name,
                    'mamba_type': mamba_type,
                    'display_name': f"{model_name}_{mamba_type}",
                    'extra_kwargs': extra_kwargs.copy(),
                })
        else:
            # Base model (no Mamba variant)
            models.append({
                'name': model_name,
                'mamba_type': None,
                'display_name': model_name,
                'extra_kwargs': extra_kwargs.copy(),
            })

    # SSM position ablation arms
    if args.position_ablation:
        wanted = set(args.position_models or POSITION_SETS)
        # The all-on arm of every model is what the SSM session already trained,
        # and the base models are what the canonical session trained. Running
        # the ablation as its own job should not retrain either of them, so
        # --position_only drops everything that is not an ablation arm.
        if args.position_only:
            models = []
        n_before = len(models)
        for model_name in MAMBA_MODELS:
            if model_name not in wanted or model_name not in POSITION_SETS:
                continue
            for mamba_type in args.mamba_variants:
                if (model_name, mamba_type) in INCOMPATIBLE_COMBINATIONS:
                    continue
                for label, kwargs in position_arms(model_name):
                    models.append({
                        'name': model_name,
                        'mamba_type': mamba_type,
                        'display_name': f'{model_name}_{mamba_type}_{label}',
                        'extra_kwargs': {**extra_kwargs, **kwargs},
                    })
        print(f'[position_ablation] added {len(models) - n_before} arms across '
              f'{len(wanted & set(POSITION_SETS))} models '
              f'x {len(args.mamba_variants)} variant(s)')

    # Add parameter-matched wider base models if requested
    if args.param_matched:
        param_config = _load_param_config(args)
        # Map: mamba model -> base model
        mamba_to_base = {m: b for b, m in [
            ('unet_v1', 'mamba_unet_v1'), ('unet_v2', 'mamba_unet_v2'),
            ('unet_resnet', 'mamba_unet_resnet'), ('deeplab_v3', 'mamba_deeplab'),
            ('fpn', 'mamba_fpn'), ('nnunet', 'mamba_nnunet'),
            ('swin_unet', 'mamba_swin_unet'), ('transunet', 'mamba_transunet'),
            ('dense_context_unet', 'mamba_dense_context_unet'),
        ]}
        base_to_mamba = {v: k for k, v in mamba_to_base.items()}

        # For each base model in the list, add a wider "param-matched" version
        # using whatever knob the model exposes (base_features, backbone, ...).
        # Models absent from param_config (those param_match.py marked UNNEEDED
        # or N/A) silently skip the wide variant.
        base_models_in_list = [m for m in models if m['mamba_type'] is None and m['name'] in base_to_mamba]
        for base_model in base_models_in_list:
            base_name = base_model['name']
            override_kwargs = param_config.get(base_name)
            if not override_kwargs:
                continue
            # Skip if the override is a no-op vs the model's defaults
            # (e.g. base_features=64 on a model whose default is also 64).
            is_default_bf = (
                set(override_kwargs.keys()) == {'base_features'}
                and override_kwargs['base_features'] == 64
            )
            if is_default_bf:
                continue
            models.append({
                'name': base_name,
                'mamba_type': None,
                'display_name': f"{base_name}_wide",
                'extra_kwargs': dict(override_kwargs),
            })

        # The base models are the canonical session's job. Retraining them here
        # costs a third of the group and, under a session name the generators
        # do not special-case, puts a second copy of every baseline row next to
        # the canonical one.
        if args.wide_only:
            models = [m for m in models if m['display_name'].endswith('_wide')]

    # Handle resume_from
    if args.resume_from:
        skip_until = args.resume_from
        found = False
        filtered_models = []
        for m in models:
            if m['display_name'] == skip_until or m['name'] == skip_until:
                found = True
            if found:
                filtered_models.append(m)

        if filtered_models:
            models = filtered_models
        else:
            print(f"Warning: --resume_from model '{skip_until}' not found in training list")

    return models


def get_img_size_for_model(model_name: str, default_size: int) -> int:
    """Get appropriate image size for model."""
    if model_name in SWIN_MODELS:
        return 224  # Swin models need 224x224
    return default_size


def train_single_model(
    model_config: Dict[str, Any],
    args,
    exp_dir: Path,
    device: torch.device
) -> Dict[str, Any]:
    """
    Train a single model and return results.
    
    Args:
        model_config: Dict with 'name', 'mamba_type', 'display_name'
        args: Command line arguments
        exp_dir: Experiment directory
        device: Training device
        
    Returns:
        Dictionary with training results and metrics
    """
    # Clean GPU memory before starting new model
    cleanup_gpu_memory()
    
    model_name = model_config['name']
    mamba_type = model_config['mamba_type']
    display_name = model_config['display_name']

    # results.json is written only after a model finishes, so its presence
    # means there is nothing left to do. Returning it -- rather than skipping
    # the model outright -- keeps the finished result in all_results.json,
    # which the resumed session rewrites from scratch.
    if args.resume:
        done = exp_dir / display_name / 'results.json'
        if done.exists():
            with open(done) as f:
                cached = json.load(f)
            print(f"\n[resume] {display_name}: already finished "
                  f"({cached.get('epochs_trained')} epochs, best val Dice "
                  f"{cached.get('best_val_dice', 0):.4f}) -- skipping")
            return cached

    print(f"\n{'='*70}")
    print(f"Training: {display_name}")
    if torch.cuda.is_available():
        print(f"GPU memory before: {torch.cuda.memory_allocated() / 1024**2:.1f}MB allocated")
    print(f"{'='*70}")
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Determine image size (as tuple for transforms)
    img_size = get_img_size_for_model(model_name, args.img_size)
    img_size_tuple = (img_size, img_size)  # Convert to (H, W) tuple
    
    # Create transforms
    train_transform = get_transforms(split='train', img_size=img_size_tuple)
    val_transform = get_transforms(split='val', img_size=img_size_tuple)
    
    # Create datasets
    train_dataset = CAMUSDataset(
        root_dir=args.data_dir,
        split='train',
        transform=train_transform,
        include_sequences=args.include_sequences
    )
    val_dataset = CAMUSDataset(
        root_dir=args.data_dir,
        split='val',
        transform=val_transform
    )
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Image size: {img_size}x{img_size}")
    
    # Create model first to determine appropriate batch size
    model_kwargs = {'in_channels': 1, 'num_classes': 4}
    if mamba_type:
        model_kwargs['mamba_type'] = mamba_type
    # Apply extra kwargs (e.g., base_features for param-matched models)
    model_kwargs.update(model_config.get('extra_kwargs', {}))
    from data.faults import active_faults
    faults = active_faults()
    if 'transunet_init' in faults and model_name == 'transunet':
        # The fault ablation: TransUNet as built before 2026-11-07 (data/faults.py).
        model_kwargs['encoder'] = 'bit'
        model_config.setdefault('extra_kwargs', {})['encoder'] = 'bit'

    model = get_model(model_name, **model_kwargs)
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batch_size = args.batch_size

    print(f"  Parameters: {num_params/1e6:.2f}M ({trainable_params/1e6:.2f}M trainable)")
    print(f"  Batch size: {batch_size}")

    # Get model-specific training overrides (use model_name, not display_name)
    model_overrides = get_model_training_overrides(model_name)
    if model_overrides:
        print(f"  Model overrides: {model_overrides}")
    
    # Micro-batching: the loader yields `micro_batch` samples and the trainer
    # accumulates gradients so the optimiser still sees `batch_size`. Falls back
    # to a plain batch when no override applies.
    micro_batch = model_overrides.get('micro_batch', batch_size)
    if micro_batch < batch_size and batch_size % micro_batch:
        raise SystemExit(
            f"micro_batch {micro_batch} must divide batch_size {batch_size} "
            f"for {display_name}; otherwise the effective batch is not {batch_size}")
    accum_steps = max(1, batch_size // micro_batch)
    if accum_steps > 1:
        print(f"  Micro-batching: {micro_batch} x {accum_steps} accumulation "
              f"= effective batch {batch_size}")

    # Create data loaders with adjusted batch size
    train_loader = DataLoader(
        train_dataset,
        batch_size=micro_batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=micro_batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Create model save directory
    model_dir = exp_dir / display_name
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Loss function
    criterion = CombinedLoss(
        dice_weight=args.dice_weight,
        ce_weight=args.ce_weight
    )
    
    # Training config — apply model-specific overrides
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=batch_size,
        learning_rate=model_overrides.get('learning_rate', args.lr),
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=model_overrides.get('scheduler', args.scheduler),
        warmup_epochs=model_overrides.get('warmup_epochs', 5),
        save_dir=str(model_dir),
        device=str(device),
        use_amp=args.mixed_precision,
        num_workers=args.num_workers,
        max_grad_norm=model_overrides.get('max_grad_norm', 0.0),
        gradient_accumulation_steps=accum_steps,
        # The Trainer has its OWN early-stopping counter, independent of the
        # EarlyStopping callback, and TrainingConfig defaults it to ON with
        # patience 20. Constructing the config without these two fields left it
        # on, so "--early_stopping 0" disabled only the callback and every run
        # still stopped at patience 20 -- the NEW-1 defect, silently intact.
        early_stopping=args.early_stopping > 0,
        patience=args.early_stopping if args.early_stopping > 0 else args.epochs,
        save_every=args.checkpoint_every,
        resume_every=args.resume_every if args.resume else 0,
        amp_dtype=args.amp_dtype,
    )

    # Print what the TRAINER will do, not what the flag says. The flag said
    # "disabled" for a whole revision while the trainer's own counter was on.
    print(f"  Early stopping (effective): "
          f"{'patience ' + str(config.patience) if config.early_stopping else 'OFF'}"
          f"  |  resume state every "
          f"{str(config.resume_every) + ' epochs' if config.resume_every else 'off'}")

    # Callbacks
    callbacks = [
        ModelCheckpoint(save_dir=str(model_dir), monitor='val_dice', mode='max'),
        TensorBoardLogger(log_dir=str(model_dir / 'logs')),
        CSVLogger(filename=str(model_dir / 'training_log.csv'))
    ]
    
    if args.early_stopping > 0:
        callbacks.insert(0, EarlyStopping(patience=args.early_stopping, mode='max'))
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=config,
        callbacks=callbacks
    )
    
    # Continue an interrupted run from its last resume point, if one exists.
    last = model_dir / 'last.pth'
    if args.resume and last.exists():
        try:
            trainer.load_checkpoint(str(last))
        except Exception as e:
            # A file that will not load is worth reporting and not worth dying
            # over: the model restarts from epoch 0, which costs time only.
            print(f"  [resume] could not load {last} ({type(e).__name__}: {e}); "
                  f"restarting this model from epoch 1")
            trainer.start_epoch = 0

    # Train
    history = trainer.train()
    # Cumulative across interruptions, so it still describes the whole run.
    training_time = trainer.elapsed_seconds

    if trainer.diverged_epoch:
        # Not a result. Rename the pre-divergence best checkpoint so no
        # evaluator mistakes it for a finished model, keep the evidence in
        # DIVERGED.json, and write NO results.json -- so a relaunch retries it
        # (e.g. with --amp_dtype bfloat16) instead of skipping it. The trainer
        # has already removed last.pth, so the retry cannot resume into NaN.
        bm = model_dir / 'best_model.pth'
        if bm.exists():
            bm.replace(model_dir / 'diverged_best_model.pth')
        with open(model_dir / 'DIVERGED.json', 'w') as f:
            json.dump({'diverged_at_epoch': trainer.diverged_epoch,
                       'best_val_dice_before': float(trainer.best_val_dice),
                       'amp_dtype': args.amp_dtype if args.mixed_precision else 'float32',
                       'training_time_seconds': training_time}, f, indent=2)
        raise RuntimeError(
            f'diverged: non-finite loss at epoch {trainer.diverged_epoch} '
            f'(amp {args.amp_dtype if args.mixed_precision else "off"}); '
            f'best val Dice before divergence {trainer.best_val_dice:.4f}')
    
    # Get best metrics
    best_val_dice = trainer.best_val_dice if hasattr(trainer, 'best_val_dice') else max(history.get('val_dice', [0]))
    
    print(f"\n  Training complete!")
    print(f"  Best Val Dice: {best_val_dice:.4f}")
    print(f"  Training time: {timedelta(seconds=int(training_time))}")
    
    # Benchmark efficiency (if not skipped)
    efficiency_results = {}
    if not args.skip_benchmark:
        try:
            benchmark = EfficiencyBenchmark(
                input_size=(1, 1, img_size, img_size),
                device=str(device),
                num_iterations=50,
                warmup_iterations=10
            )
            result = benchmark.benchmark(model, display_name)
            efficiency_results = {
                'params_M': result.num_parameters / 1e6,
                'inference_time_ms': result.inference_time_ms,
                'memory_MB': result.memory_mb,
                'flops_G': getattr(result, 'flops', 0) / 1e9 if hasattr(result, 'flops') else None
            }
        except Exception as e:
            print(f"  Warning: Benchmark failed - {e}")
    
    # Save model info
    # NOTE: ``extra_kwargs`` is critical for parameter-matched ``_wide``
    # variants -- without it, evaluate_all_models.py would reconstruct the
    # model with default base_features and fail to load the checkpoint with
    # a "size mismatch" error.
    results = {
        'model_name': model_name,
        'display_name': display_name,
        'mamba_type': mamba_type,
        'extra_kwargs': model_config.get('extra_kwargs', {}),
        'img_size': img_size,
        'num_params': num_params,
        'trainable_params': trainable_params,
        'best_val_dice': float(best_val_dice),
        'training_time_seconds': training_time,
        'epochs_trained': len(history.get('train_loss', [])),
        # Precision this model trained under -- the canonical sessions are all
        # float16, so any bfloat16 row is a deviation to state in Methods.
        'amp_dtype': args.amp_dtype if args.mixed_precision else 'float32',
        # Pipeline faults deliberately reintroduced for the fault ablation; empty for every normal run.
        'faults': sorted(faults),
        'final_train_loss': float(history.get('train_loss', [0])[-1]) if history.get('train_loss') else None,
        'final_val_loss': float(history.get('val_loss', [0])[-1]) if history.get('val_loss') else None,
        **efficiency_results
    }
    
    # Save individual results
    with open(model_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Clean up TensorBoard logs to save disk space (CSV log is enough)
    import shutil
    tb_log_dir = model_dir / 'logs'
    if tb_log_dir.exists():
        shutil.rmtree(tb_log_dir)

    # Aggressively clean up GPU memory
    # Delete all objects that may hold GPU references
    del model
    del trainer
    del train_loader
    del val_loader
    del train_dataset
    del val_dataset

    # Force garbage collection and clear CUDA cache
    cleanup_gpu_memory()

    print(f"  Memory cleaned. GPU memory after cleanup: "
          f"{torch.cuda.memory_allocated() / 1024**2:.1f}MB allocated, "
          f"{torch.cuda.memory_reserved() / 1024**2:.1f}MB reserved" if torch.cuda.is_available() else "")
    
    return results


def train_single_model_cv(
    model_config: Dict[str, Any],
    args,
    exp_dir: Path,
    device: torch.device,
    n_folds: int = 5
) -> Dict[str, Any]:
    """
    Train a single model with k-fold cross-validation.

    Returns dict with mean±std metrics across folds.
    """
    from data.dataloader import get_cross_val_dataloaders

    model_name = model_config['name']
    mamba_type = model_config['mamba_type']
    display_name = model_config['display_name']

    cleanup_gpu_memory()
    set_seed(args.seed)

    img_size = get_img_size_for_model(model_name, args.img_size)
    img_size_tuple = (img_size, img_size)

    print(f"\n{'='*70}")
    print(f"Training: {display_name} ({n_folds}-fold CV)")
    print(f"{'='*70}")

    # Get CV folds
    folds = get_cross_val_dataloaders(
        root_dir=args.data_dir,
        n_folds=n_folds,
        batch_size=args.batch_size,
        img_size=img_size_tuple,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    fold_results = []

    for fold_idx, fold_data in enumerate(folds):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        cleanup_gpu_memory()
        set_seed(args.seed + fold_idx)

        # Create model
        model_kwargs = {'in_channels': 1, 'num_classes': 4}
        if mamba_type:
            model_kwargs['mamba_type'] = mamba_type
        model_kwargs.update(model_config.get('extra_kwargs', {}))
        model = get_model(model_name, **model_kwargs)
        model = model.to(device)

        num_params = sum(p.numel() for p in model.parameters())
        batch_size = args.batch_size

        fold_dir = exp_dir / display_name / f'fold_{fold_idx}'
        fold_dir.mkdir(parents=True, exist_ok=True)

        criterion = CombinedLoss(dice_weight=args.dice_weight, ce_weight=args.ce_weight)

        model_overrides = get_model_training_overrides(model_name)
        config = TrainingConfig(
            epochs=args.epochs, batch_size=batch_size,
            learning_rate=model_overrides.get('learning_rate', args.lr),
            weight_decay=args.weight_decay,
            optimizer=args.optimizer,
            scheduler=model_overrides.get('scheduler', args.scheduler),
            warmup_epochs=model_overrides.get('warmup_epochs', 5),
            save_dir=str(fold_dir), device=str(device),
            use_amp=args.mixed_precision, num_workers=args.num_workers,
            max_grad_norm=model_overrides.get('max_grad_norm', 0.0),
            # Same fix as the main path: the Trainer's internal counter must
            # follow --early_stopping, or it stays on at patience 20.
            early_stopping=args.early_stopping > 0,
            patience=args.early_stopping if args.early_stopping > 0 else args.epochs,
        )

        callbacks = [
            ModelCheckpoint(save_dir=str(fold_dir), monitor='val_dice', mode='max'),
            CSVLogger(filename=str(fold_dir / 'training_log.csv')),
        ]
        if args.early_stopping > 0:
            callbacks.insert(0, EarlyStopping(patience=args.early_stopping, mode='max'))

        trainer = Trainer(
            model=model, train_loader=fold_data['train'],
            val_loader=fold_data['val'], criterion=criterion,
            config=config, callbacks=callbacks,
        )

        history = trainer.train()
        best_dice = trainer.best_val_dice

        fold_results.append({
            'fold': fold_idx,
            'best_val_dice': float(best_dice),
            'epochs_trained': len(history.get('train_loss', [])),
        })

        print(f"  Fold {fold_idx + 1} Best Dice: {best_dice:.4f}")
        del model, trainer
        cleanup_gpu_memory()

    # Aggregate
    import numpy as np
    dices = [r['best_val_dice'] for r in fold_results]
    results = {
        'display_name': display_name,
        'model_name': model_name,
        'mamba_type': mamba_type,
        'cv_folds': n_folds,
        'cv_dice_mean': float(np.mean(dices)),
        'cv_dice_std': float(np.std(dices)),
        'cv_dice_per_fold': dices,
        'num_params': num_params,
    }

    print(f"\n  CV Result: Dice = {results['cv_dice_mean']:.4f} ± {results['cv_dice_std']:.4f}")

    # Save
    model_dir = exp_dir / display_name
    with open(model_dir / 'cv_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


def merge_shard_results(exp_dir: Path) -> None:
    """Combine per-shard result files into the all_results.json consumers read.

    Every downstream generator (fill_tables.load_all_results,
    load_training_summaries, the evaluation scripts) expects one
    all_results.json per session, so a sharded run is not finished until this
    has run. Ordering follows experiment_config.json's recorded plan so the file
    is identical whichever shard happened to finish first -- otherwise the same
    session would produce a different artefact on every rerun.
    """
    shards = sorted(exp_dir.glob('all_results_shard*.json'))
    if not shards:
        raise SystemExit(f'No all_results_shard*.json in {exp_dir}')

    merged = []
    for s in shards:
        with open(s) as f:
            merged.extend(json.load(f))

    cfg_path = exp_dir / 'experiment_config.json'
    if cfg_path.exists():
        with open(cfg_path) as f:
            order = json.load(f).get('models_to_train', [])
        rank = {name: i for i, name in enumerate(order)}
        merged.sort(key=lambda r: rank.get(r.get('display_name'), len(rank)))

    out = exp_dir / 'all_results.json'
    with open(out, 'w') as f:
        json.dump(merged, f, indent=2)

    failed = [r['display_name'] for r in merged if 'error' in r]
    print(f'Merged {len(shards)} shards -> {out} ({len(merged)} models)')
    if failed:
        print(f'  {len(failed)} failed: {", ".join(failed)}')

    create_csv_summary(merged, exp_dir / 'summary.csv')


def main():
    # Several status lines print emoji. On a console or pipe whose encoding
    # cannot represent them (Windows cp1252), print() raises -- once at the very
    # end of a successful run, turning it into exit code 1 after everything was
    # saved, and once inside check_mamba_installation, where a try/except hid it
    # and replaced the real kernel status with "could not check". Replace
    # unencodable characters instead of failing.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass

    args = parse_args()

    # Before anything touches CUDA. Off by default so the sessions already on
    # disk stay reproducible by their own recipe; every session from the
    # revision onward passes --pin full.
    determinism = None
    if args.pin != 'off':
        determinism = pin_determinism(args.seed, args.pin)
        print(f"\nDeterminism pinned (--pin {args.pin}): "
              f"TF32 matmul={determinism['tf32_matmul']}, "
              f"TF32 cuDNN={determinism['tf32_cudnn']}, "
              f"cuDNN deterministic={determinism['cudnn_deterministic']}, "
              f"benchmark={determinism['cudnn_benchmark']}")

    # Check if mamba-ssm is properly configured for Mamba models
    if not args.base_only or (args.models and any('mamba' in m.lower() for m in args.models)):
        check_mamba_installation()
    
    # Create experiment directory
    exp_name = args.exp_name or datetime.now().strftime('benchmark_%Y%m%d_%H%M%S')
    exp_dir = Path(args.output_dir) / exp_name

    if args.merge_shards:
        merge_shard_results(exp_dir)
        return

    exp_dir.mkdir(parents=True, exist_ok=True)

    # Get models to train
    models_to_train = get_models_to_train(args)

    # Take every Nth model. Round-robin rather than contiguous blocks so the
    # expensive models (DenseContextU-Net and FPN are an order of magnitude
    # slower than the U-Nets) spread across shards instead of landing in one.
    if args.num_shards > 1:
        if not 0 <= args.shard < args.num_shards:
            raise SystemExit(f'--shard must be in [0, {args.num_shards})')
        total = len(models_to_train)
        models_to_train = models_to_train[args.shard::args.num_shards]
        print(f'[shard {args.shard}/{args.num_shards}] training '
              f'{len(models_to_train)} of {total} models')

    if not models_to_train:
        print("No models to train!")
        return
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Print training plan
    print("\n" + "="*70)
    print("Q1 PAPER BENCHMARKING - TRAINING PLAN")
    print("="*70)
    print(f"\nExperiment: {exp_name}")
    print(f"Output directory: {exp_dir}")
    print(f"Device: {device}")
    print(f"Models to train: {len(models_to_train)}")
    print(f"\nModels:")
    for i, m in enumerate(models_to_train, 1):
        print(f"  {i:2d}. {m['display_name']}")
    print(f"\nTraining settings:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Optimizer: {args.optimizer}")
    print(f"  Scheduler: {args.scheduler}")
    print(f"  Early stopping: {args.early_stopping if args.early_stopping > 0 else 'Disabled'}")
    print(f"  Include sequences: {args.include_sequences}")
    if args.cross_val:
        print(f"  Cross-validation: {args.n_folds}-fold")
    
    if args.dry_run:
        print("\n[DRY RUN] Training not executed.")
        return
    
    # Save experiment config
    config = vars(args).copy()
    config['models_to_train'] = [m['display_name'] for m in models_to_train]
    config['start_time'] = datetime.now().isoformat()
    if args.num_shards > 1:
        # Every shard would otherwise race to write this file with its own
        # subset as "the" plan. Shard 0 writes it and records the whole plan.
        config['models_to_train'] = [m['display_name']
                                     for m in get_models_to_train(args)]

    # Record the hardware and library versions this session ran on. Previous
    # sessions stored only device="cuda", so there is no way to tell from the
    # artefacts which GPU produced them -- and that matters: TF32 is enabled by
    # default on Ampere and later but does not exist on Turing, and the
    # Mamba-2 shared-memory ceiling is a property of the compute capability.
    # Comparing runs across GPU generations is a confound, so it has to be
    # visible in the artefact rather than remembered.
    config['environment'] = {
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'compute_capability': (
            '%d.%d' % torch.cuda.get_device_capability(0)
            if torch.cuda.is_available() else None),
        'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
        'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        # What --pin actually set, or None when the session ran unpinned. The
        # flags above are the observed state; this records the intent, so a
        # session that was meant to be pinned and silently was not is visible.
        'determinism': determinism,
    }
    if args.num_shards == 1 or args.shard == 0:
        with open(exp_dir / 'experiment_config.json', 'w') as f:
            json.dump(config, f, indent=2)
    
    # Train all models
    all_results = []
    results_path = (exp_dir / f'all_results_shard{args.shard}.json'
                    if args.num_shards > 1 else exp_dir / 'all_results.json')
    total_start = time.time()
    
    for i, model_config in enumerate(models_to_train, 1):
        print(f"\n\n{'#'*70}")
        print(f"# MODEL {i}/{len(models_to_train)}: {model_config['display_name']}")
        print(f"{'#'*70}")
        
        try:
            if args.cross_val:
                results = train_single_model_cv(model_config, args, exp_dir, device, n_folds=args.n_folds)
            else:
                results = train_single_model(model_config, args, exp_dir, device)
            all_results.append(results)
            
            # Save aggregated results after each model
            with open(results_path, 'w') as f:
                json.dump(all_results, f, indent=2)
                
        except Exception as e:
            print(f"\n  ERROR: Training failed - {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                'display_name': model_config['display_name'],
                'error': str(e)
            })
        finally:
            # Always clean up GPU memory between models
            cleanup_gpu_memory()
    
    total_time = time.time() - total_start
    
    # Print summary
    print("\n\n" + "="*70)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"\nTotal training time: {timedelta(seconds=int(total_time))}")
    print(f"Results saved to: {exp_dir}")
    
    # Print results table
    print("\n" + "-"*90)
    print(f"{'Model':<35} {'Params':>10} {'Val Dice':>10} {'Time':>12} {'Inf. (ms)':>10}")
    print("-"*90)
    
    for r in all_results:
        if 'error' in r:
            print(f"{r['display_name']:<35} {'ERROR':>10}")
        else:
            params = f"{r['num_params']/1e6:.2f}M"
            dice = f"{r['best_val_dice']:.4f}"
            time_str = str(timedelta(seconds=int(r['training_time_seconds'])))
            inf_time = f"{r.get('inference_time_ms', 0):.2f}" if r.get('inference_time_ms') else 'N/A'
            print(f"{r['display_name']:<35} {params:>10} {dice:>10} {time_str:>12} {inf_time:>10}")
    
    print("-"*90)
    
    # Create CSV summary
    create_csv_summary(all_results, exp_dir / 'summary.csv')
    
    print(f"\n✅ All results saved to: {exp_dir}")
    print("\nNext steps:")
    print("  1. Evaluate on test set: python scripts/evaluate.py --checkpoint_dir", exp_dir)
    print("  2. Run benchmark: python scripts/benchmark.py --all")
    print("  3. Generate figures for paper")


def create_csv_summary(results: List[Dict], output_path: Path):
    """Create CSV summary of all results."""
    import csv
    
    if not results:
        return
    
    # Get all keys
    all_keys = set()
    for r in results:
        all_keys.update(r.keys())
    
    # Remove 'error' from keys and sort
    keys = sorted([k for k in all_keys if k != 'error'])
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['display_name'] + keys)
        writer.writeheader()
        for r in results:
            if 'error' not in r:
                writer.writerow({k: r.get(k, '') for k in ['display_name'] + keys})
    
    print(f"\nCSV summary saved to: {output_path}")


if __name__ == '__main__':
    main()
