import os
import random
import numpy as np
import torch
import torch.nn as nn
import argparse

from utils import logger
from utils.hparams import HParams
from utils.utils import make_save_dir, get_optimizer
from loss import FocalLoss
from dataset import get_loader
from model import ChordConditionedMelodyTransformer as CMT
from trainer import CMTtrainer



# """Main training script for Chord Conditioned Melody Transformer."""
# print("[DEBUG] run.main() entered")
# try:
#     with open('debug_run_trace.txt', 'a', encoding='utf-8') as _f:
#         _f.write('[TRACE] Entered main()\n')
# except Exception:
#     pass

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Chord Conditioned Melody Transformer')
    parser.add_argument('--idx', type=int, help='experiment number', default=0)
    parser.add_argument('--gpu_index', '-g', type=int, default=0, help='GPU index')
    parser.add_argument('--ngpu', type=int, default=1, help='Number of GPUs (0 = CPU)')
    parser.add_argument('--optim_name', type=str, default='adam', help='Optimizer name')
    parser.add_argument('--restore_epoch', type=int, default=-1, help='Epoch to restore from')
    parser.add_argument('--load_rhythm', dest='load_rhythm', action='store_true',
                        help='Load pre-trained rhythm model')
    parser.add_argument('--seed', type=str, default=1, help='Random seed')
    parser.add_argument('--sample', dest='sample', action='store_true',
                        help='Generate samples instead of training')
    args = parser.parse_args()

    # Setup device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:%d" % args.gpu_index if use_cuda else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Using device: {device}")

    # Load configuration
    hparam_file = os.path.join(os.getcwd(), "hparams-sampling.yaml")
    config = HParams.load(hparam_file)

    data_config = config.data_io
    model_config = config.model
    exp_config = config.experiment

    # Setup experiment directory
    asset_root = config.asset_root
    asset_path = os.path.join(asset_root, 'idx%03d' % args.idx)
    make_save_dir(asset_path, config)
    logger.logging_verbosity(1)
    logger.add_filehandler(os.path.join(asset_path, "log.txt"))

    # Set random seed for reproducibility
    seed = int(args.seed)
    if seed > 0:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        logger.info(f"Random seed set to: {seed}")

    # Get data loaders
    logger.info("Loading data...")
    train_loader = get_loader(data_config, model_config['frame_per_bar'], model_config['num_bars'], mode='train')
    eval_loader = get_loader(data_config, model_config['frame_per_bar'], model_config['num_bars'], mode='eval')
    test_loader = get_loader(data_config, model_config['frame_per_bar'], model_config['num_bars'], mode='test')

    # Build model
    logger.info("Building model...")
    model = CMT(**model_config)

    # Setup multi-GPU if specified
    if args.ngpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.ngpu)))
    model.to(device)

    # if torch.cuda.is_available():
    #     model = torch.compile(model)
    #     logger.info("Model compiled with torch.compile!")
    # else:
    #     logger.info("Couldn't use torch.compile (CPU)")

    # Setup loss functions
    nll_criterion = nn.NLLLoss().to(device)
    pitch_criterion = FocalLoss(gamma=2).to(device)
    criterion = (nll_criterion, pitch_criterion)

    # Setup optimizer with different learning rates for rhythm and pitch
    if args.load_rhythm:
        rhythm_params = list()
        pitch_params = list()
        param_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        for name, param in param_model.named_parameters():
            if 'rhythm' in name:
                rhythm_params.append(param)
            else:
                pitch_params.append(param)
        rhythm_param_dict = {'params': rhythm_params, 'lr': 1e-6}
        pitch_param_dict = {'params': pitch_params}
        params = [rhythm_param_dict, pitch_param_dict]
    else:
        params = model.parameters()

    optimizer = get_optimizer(params, config.experiment['lr'],
                            config.optimizer, name=args.optim_name)

    # Create trainer
    trainer = CMTtrainer(asset_path, model, criterion, optimizer,
                        train_loader, eval_loader, test_loader,
                        device, exp_config)

    # Run training or sampling
    if args.sample:
        logger.info("Starting sampling...")
        # print("[DEBUG] About to call trainer.sampling(...) on epoch=", args.restore_epoch)
        try:
            with open('debug_run_trace.txt', 'a', encoding='utf-8') as _f:
                _f.write('[TRACE] Calling trainer.sampling(...)\n')
        except Exception:
            pass
        trainer.sampling(seed, restore_epoch=args.restore_epoch, load_rhythm=args.load_rhythm)
        # print("[DEBUG] trainer.sampling(...) returned")
        try:
            with open('debug_run_trace.txt', 'a', encoding='utf-8') as _f:
                _f.write('[TRACE] trainer.sampling returned\n')
        except Exception:
            pass
    else:
        logger.info("Starting training...")
        trainer.train(seed=seed, restore_epoch=args.restore_epoch, load_rhythm=args.load_rhythm)

if __name__ == "__main__":
    main()