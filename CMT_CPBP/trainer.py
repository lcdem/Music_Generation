import torch
from collections import defaultdict
import random
import pickle
import os
import sys
from scipy.sparse import csc_matrix

from utils import logger
from utils.metrics import cal_metrics
from utils.utils import *
from dataset import collate_fn
from torch.amp import autocast, GradScaler # torch.cuda.amp is deprecated

x_fontdict = {'fontsize': 6,
             'verticalalignment': 'top',
             'horizontalalignment': 'left',
             'rotation': 'vertical',
             'rotation_mode': 'anchor'}
y_fontdict = {'fontsize': 6}

class BaseTrainer:
    """Base trainer class with common functionality for training neural models."""
    
    def __init__(self, asset_path, model, criterion, optimizer,
                 train_loader, eval_loader, test_loader, device, config):
        self.asset_path = asset_path
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.verbose = config['verbose']

        # Metrics
        self.metrics = config['metrics']

        # Dataloaders
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.test_loader = test_loader

        # Mixed precision training
        self.scaler = GradScaler() if torch.cuda.is_available() else None

        self.loading_epoch = 1
        self.current_step = 0
        self.losses = defaultdict(list)

    def _step(self, loss, **kwargs):
        raise NotImplementedError()

    def _epoch(self, epoch, mode, **kwargs):
        raise NotImplementedError()

    def train(self, **kwargs):
        raise NotImplementedError()

    def load_model(self, restore_epoch, load_rhythm=False):
        """Load model checkpoint from disk."""
        logger.info("Loading model")

        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        restore_ckpt = os.path.join(self.asset_path, 'model', 'checkpoint_%d.pth.tar' % restore_epoch)
        
        if not (os.path.isfile(restore_ckpt) or load_rhythm):
            logger.info("No checkpoint found for epoch %d" % restore_epoch)
        else:
            if os.path.isfile(restore_ckpt):
                checkpoint = torch.load(restore_ckpt, map_location=self.device)
                model.load_state_dict(checkpoint['model'])
                self.optimizer.load_state_dict(checkpoint['optimizer'])
                self.current_step = checkpoint['current_step']
                self.loading_epoch = checkpoint['epoch'] + 1
                logger.info("Restored model from epoch %d" % restore_epoch)
            else:
                # Utiliser os.path pour gérer les chemins de manière cross-platform
                rhythm_asset_path = os.path.join(os.path.dirname(self.asset_path),
                                                'idx%03d' % self.config['restore_rhythm']['idx'])
                rhythm_ckpt = os.path.join(rhythm_asset_path, 'model',
                           'checkpoint_%d.pth.tar' % self.config['restore_rhythm']['epoch'])
                checkpoint = torch.load(rhythm_ckpt, map_location=self.device)
                model_dict = model.state_dict()
                rhythm_state_dict = {k: v for k, v in checkpoint['model'].items() if 'rhythm' in k}
                model_dict.update(rhythm_state_dict)
                model.load_state_dict(model_dict)
                logger.info("Restored rhythm model")

    def save_model(self, epoch, current_step):
        """Save model checkpoint to disk."""
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        logger.info('Saving model, Epoch %d, step %d' % (epoch, current_step))
        model_save_path = os.path.join(self.asset_path, 'model', 'checkpoint_%d.pth.tar' % epoch)
        state_dict = {
            'model': model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'current_step': current_step,
            'epoch': epoch
        }
        torch.save(state_dict, model_save_path)

    def adjust_learning_rate(self, factor=0.5, min_lr=0.000001):
        """Adjust learning rate if validation loss plateaus."""
        losses = self.losses['eval']
        if len(losses) > 4 and losses[-1] > np.mean(losses[-4:-1]):
            for i, param_group in enumerate(self.optimizer.param_groups):
                old_lr = float(param_group['lr'])
                new_lr = max(old_lr * factor, min_lr)
                param_group['lr'] = new_lr
                logger.info('Adjusting learning rate from %.6f to %.6f' % (old_lr, new_lr))


class CMTtrainer(BaseTrainer):
    """Trainer for Chord Conditioned Melody Transformer."""
    
    def __init__(self, asset_path, model, criterion, optimizer,
                 train_loader, eval_loader, test_loader, device, config):
        super(CMTtrainer, self).__init__(asset_path, model, criterion, optimizer,
                                         train_loader, eval_loader, test_loader,
                                         device, config)
        # for logging
        self.losses = defaultdict(list)
        self.tf_writer = get_tfwriter(asset_path)

    def train(self, seed, **kwargs):
        """Train the model."""
        self.load_model(kwargs["restore_epoch"], kwargs["load_rhythm"])

        for epoch in range(self.loading_epoch, self.config['max_epoch']):
            logger.info("")
            logger.info("Epoch %d" % epoch)

            # Training
            logger.info("========== Train epoch %d ==========" % epoch)
            self._epoch(epoch, 'train', self.config['rhythm_only'])

            # Validation and sampling
            with torch.no_grad():
                logger.info("========== Valid epoch %d ==========" % epoch)
                self._epoch(epoch, 'eval', self.config['rhythm_only'])
                
                if epoch > self.loading_epoch and ((epoch < 100 and epoch % 10 == 0) or epoch % 100 == 0):
                    self.save_model(epoch, self.current_step)
                    if not self.config['rhythm_only']:
                        self._sampling(epoch, seed)
    
    def sampling(self, seed, **kwargs):
        """Generate samples from a trained model checkpoint."""
        self.load_model(kwargs["restore_epoch"], kwargs["load_rhythm"])

        with torch.no_grad():
            if not self.config['rhythm_only']:
                self._sampling(kwargs["restore_epoch"], seed)

    def _step(self, loss, **kwargs):
        """Perform one training step."""
        self.optimizer.zero_grad()
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        
        self.current_step += 1

    def _epoch(self, epoch, mode, rhythm_only=False, **kwargs):
        """Run one epoch of training/validation."""
        # Set model mode
        if mode == 'train':
            self.model.train()
            loader = self.train_loader
        elif mode == 'eval':
            self.model.eval()
            loader = self.eval_loader
        else:
            self.model.eval()
            loader = self.test_loader

        results = defaultdict(float)
        total_pitch_loss = 0.
        total_rhythm_loss = 0.
        num_total = 0
        
        for i, data in enumerate(loader):
            # Move data to device
            for key in data.keys():
                if key != 'name':
                    data[key] = data[key].to(self.device)
            
            use_amp = (mode == 'train' and self.scaler is not None)

            with autocast(device_type="cuda", enabled=use_amp):
            
                # Forward pass
                result_dict = self.model(data['rhythm'], data['pitch'][:, :-1],
                                        data['chord'], False, rhythm_only)
                rhythm_out = result_dict['rhythm']
                rhythm_out = rhythm_out.view(-1, rhythm_out.size(-1))
                num_total += rhythm_out[:, 0].numel()
                
                if not rhythm_only:
                    pitch_out = result_dict['pitch']
                    pitch_out = pitch_out.view(-1, pitch_out.size(-1))

                # Calculate loss
                rhythm_criterion = self.criterion[0]
                pitch_criterion = self.criterion[1]

                rhythm_loss = rhythm_criterion(rhythm_out, (data['rhythm'][:, 1:].contiguous().view(-1)).long())
                total_rhythm_loss += rhythm_loss.item()

                result = dict()
                result.update(cal_metrics(rhythm_out, data['rhythm'][:, 1:].contiguous().view(-1),
                                        self.metrics, mode, name='rhythm'))

                if rhythm_only:
                    pitch_loss = torch.tensor(0.0, device=self.device)
                else:
                    pitch_loss = pitch_criterion(pitch_out, data['pitch'][:, 1:].contiguous().view(-1))
                    total_pitch_loss += pitch_loss.item()
                    result.update(cal_metrics(pitch_out, data['pitch'][:, 1:].contiguous().view(-1),
                                            self.metrics, mode, name='pitch'))

                loss = pitch_loss + rhythm_loss

            for key, val in result.items():
                results[key] += val

            # Training step
            if mode == 'train':
                self._step(loss)
                if self.verbose and self.current_step % 100 == 0:
                    logger.info("%d training steps" % self.current_step)
                    print_dict = {'nll': loss.item()}
                    print_dict.update({
                        'nll_pitch': pitch_loss,
                        'nll_rhythm': rhythm_loss})
                    print_result(print_dict, result)

        # Log epoch statistics
        results = {key: val / len(loader) for key, val in results.items()}
        footer = '/' + mode
        losses = {
            'nll' + footer: (total_rhythm_loss + total_pitch_loss) / len(loader),
            'nll_pitch' + footer: total_pitch_loss / len(loader),
            'nll_rhythm' + footer: total_rhythm_loss / len(loader)
        }
        print_result(losses, results)
        tensorboard_logging_result(self.tf_writer, epoch, losses)
        tensorboard_logging_result(self.tf_writer, epoch, results)

        self.losses[mode].append((total_rhythm_loss + total_pitch_loss) / len(loader))
        if mode == 'eval':
            self.adjust_learning_rate()

    def _sampling(self, epoch, seed):
        """Generate melody samples."""
        self.model.eval()
        loader = self.test_loader
        asset_path = os.path.join(self.asset_path)

        logger.info(f"Sampling {self.config['num_sample']} songs")
        logger.info(f"Test dataset size: {len(loader.dataset)}")
        indices = random.sample(range(len(loader.dataset)), self.config["num_sample"])

        batch = collate_fn([loader.dataset[i] for i in indices])
        torch.set_printoptions(threshold=10_000)
        # logger.info(f"Batch from collate fn: \n{batch}")
        for key in batch.keys():
            if key != 'name':
                batch[key] = batch[key].to(self.device)
        
        prime = batch['pitch'][:, :self.config["num_prime"]]
        
        if isinstance(self.model, torch.nn.DataParallel):
            model = self.model.module
        else:
            model = self.model
        
        prime_rhythm = batch['rhythm'][:, :self.config["num_prime"]]
        
        # ------------------- Sampling with CP or CMT -------------------
        # Check in config if CP is activated
        use_cp = getattr(model, 'cp', None) is not None and model.cp.config.get('activate', False)
        if use_cp:
            all_pitch, all_rhythm = [], []
            # Generate samples for each sample in the batch (CP does not support batch generation)
            for sample_id in range(batch['name'].shape[0]):
                sample_key = int(batch['key'].detach().cpu().numpy()[sample_id])
                song_name = batch['name'][sample_id]
                logger.info("Generating with CP constraints")
                result_one_sample = model.sampling_with_cp(
                    prime_rhythm[sample_id].unsqueeze(0), # (1, 128)
                    prime[sample_id].unsqueeze(0), # (1, 128)
                    batch['chord'][sample_id].unsqueeze(0), # (1, 128)
                    epoch,
                    song_name,
                    sample_key,
                    sample_id,
                    seed,
                    self.config["topk"], self.config['attention_map']
                )
                all_pitch.append(result_one_sample['pitch'][0])
                all_rhythm.append(result_one_sample['rhythm'][0])
                            
            result_dict = {
                'pitch': torch.stack(all_pitch),
                'rhythm': torch.stack(all_rhythm)
            }

        else:
            logger.info("Generating with CMT only")
            logger.info("")
            
            result_dict = model.sampling(
                prime_rhythm, prime, batch['chord'],
                self.config["topk"], self.config['attention_map']
            )

        # ------------------- Saving samples to files -------------------
        logger.info("========== Sampling result of epoch %03d ==========" % epoch)

        prefix = 'cp' if use_cp else 'cmt'
        sample_path = self.config['sample_paths'][prefix]
        os.makedirs(os.path.join(asset_path, sample_path, 'epoch_%03d' % epoch, 'testing_samples_%s' % prefix), exist_ok=True)
        
        pitch_idx = result_dict['pitch'].cpu().numpy()
        for sample_id in range(pitch_idx.shape[0]):
            logger.info(("Sample %02d : " % sample_id) + 
                       str(pitch_idx[sample_id][self.config["num_prime"]:self.config["num_prime"]+20]))
            
            is_ckey_dataset = self.config['has_song_name'] # pcq song_name existe seulement dans instance_pkl_8bars_fpb16_48p_ckey, pas dans instance_pkl_8bars_fpb16_48p_12keys
            song_name = batch['name'][sample_id] if is_ckey_dataset else 'epoch_%03d' % epoch
            logger.info(f"Song name: {song_name}")

            save_path = os.path.join(
                asset_path, sample_path, 'epoch_%03d' % epoch, 'testing_samples_%s' % prefix,
                '{song_name}_{prefix}_sample{sample_id}_{seed}.mid'.format(
                    seed=seed, prefix=prefix, sample_id=sample_id, song_name=song_name
                )
            )   
            gt_pitch = batch['pitch'].cpu().numpy()
            gt_chord = batch['chord'][:, :-1].cpu().numpy()

            sample_dict = {
                'pitch': pitch_idx[sample_id],
                'rhythm': result_dict['rhythm'][sample_id].cpu().numpy(),
                'chord': csc_matrix(gt_chord[sample_id])
            }

            with open(save_path.replace('.mid', '.pkl'), 'wb') as f_samp:
                pickle.dump(sample_dict, f_samp)
            
            instruments = pitch_to_midi(pitch_idx[sample_id], gt_chord[sample_id], 
                                       model.frame_per_bar, save_path)
            

            # Save groundtruth
            logger.info(("Groundtruth %02d : " % sample_id) +
                       str(gt_pitch[sample_id, self.config["num_prime"]:self.config["num_prime"] + 20]))
            
            gt_path = os.path.join(
                asset_path, sample_path, 'epoch_%03d' % epoch,
                '{song_name}_groundtruth{sample_id}_{seed}.mid'.format(
                    epoch=epoch, prefix=prefix, sample_id=sample_id, song_name=song_name, seed=seed
                )
            )
            
            gt_dict = {
                'pitch': gt_pitch[sample_id, :-1],
                'rhythm': batch['rhythm'][sample_id, :-1].cpu().numpy(),
                'chord': csc_matrix(gt_chord[sample_id])
            }
            
            with open(gt_path.replace('.mid', '.pkl'), 'wb') as f_gt:
                pickle.dump(gt_dict, f_gt)
            
            gt_instruments = pitch_to_midi(gt_pitch[sample_id, :-1], gt_chord[sample_id], 
                                          model.frame_per_bar, gt_path)
            
            # save_instruments_as_image(save_path.replace('.mid', '.jpg'), instruments,
            #                         frame_per_bar=model.frame_per_bar,
            #                         num_bars=(model.max_len // model.frame_per_bar))
            # save_instruments_as_image(gt_path.replace('.mid', '.jpg'), gt_instruments,
            #                         frame_per_bar=model.frame_per_bar,
            #                         num_bars=(model.max_len // model.frame_per_bar))

            if self.config['attention_map']:
                os.makedirs(os.path.join(asset_path, 'attention_map', 'epoch_%03d' % epoch,
                                         'RDec-Chord', 'sample_%02d' % sample_id), exist_ok=True)

                for head_num in range(8):
                    for l, w in enumerate(result_dict['weights_bdec']):
                        fig_w = plt.figure(figsize=(8, 8))
                        ax_w = fig_w.add_subplot(1, 1, 1)
                        heatmap_w = ax_w.pcolor(w[sample_id, head_num].cpu().numpy(), cmap='Reds')
                        ax_w.set_xticks(np.arange(0, self.model.module.max_len))
                        ax_w.xaxis.tick_top()
                        ax_w.set_yticks(np.arange(0, self.model.module.max_len))
                        ax_w.set_xticklabels(rhythm_to_symbol_list(result_dict['rhythm'][sample_id].cpu().numpy()),
                                             fontdict=x_fontdict)
                        chord_symbol_list = [''] * pitch_idx.shape[1]
                        for t in sorted(chord_array_to_dict(gt_chord[sample_id]).keys()):
                            chord_symbol_list[t] = chord_array_to_dict(gt_chord[sample_id])[t].tolist()
                        ax_w.set_yticklabels(chord_to_symbol_list(gt_chord[sample_id]), fontdict=y_fontdict)
                        ax_w.invert_yaxis()
                        plt.savefig(os.path.join(asset_path, 'attention_map', 'epoch_%03d' % epoch, 'RDec-Chord',
                                                 'sample_%02d' % sample_id,
                                                 'epoch%03d_RDec-Chord_sample%02d_head%02d_layer%02d.jpg' % (
                                                 epoch, sample_id, head_num, l)))
                        plt.close()