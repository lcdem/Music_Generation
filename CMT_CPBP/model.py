import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys
from layers import DynamicPositionEmbedding, SelfAttentionBlock
from cp import ConstraintProgramming as CP
from utils import logger
import os
import dill
import subprocess
import chords_operations
import preparing_constraints

class ChordConditionedMelodyTransformer(nn.Module):
    """
    Chord Conditioned Melody Transformer (CMT) with Constraint Programming integration.
    
    This model generates melodies conditioned on chord progressions using a transformer
    architecture with optional use of constraint programming (CP) for rhythm and pitch patterns.
    """
    
    def __init__(self, num_pitch=89, frame_per_bar=16, num_bars=8,
                 chord_emb_size=128, pitch_emb_size=128, hidden_dim=128,
                 key_dim=128, value_dim=128, num_layers=6, num_heads=4,
                 input_dropout=0.0, layer_dropout=0.0, attention_dropout=0.0, cp=None):
        super(ChordConditionedMelodyTransformer, self).__init__()

        self.max_len = frame_per_bar * num_bars
        self.frame_per_bar = frame_per_bar
        self.num_chords = 12
        self.num_pitch = num_pitch
        self.num_rhythm = 3

        # Embedding sizes
        self.chord_emb_size = chord_emb_size
        self.rhythm_emb_size = pitch_emb_size // 8
        self.pitch_emb_size = pitch_emb_size
        self.chord_hidden = 7 * (pitch_emb_size // 32)
        self.rhythm_hidden = 9 * (pitch_emb_size // 16)
        self.hidden_dim = hidden_dim

        # Embedding layers
        self.chord_emb = nn.Parameter(torch.randn(self.num_chords, self.chord_emb_size,
                                                  dtype=torch.float, requires_grad=True))
        self.rhythm_emb = nn.Embedding(self.num_rhythm, self.rhythm_emb_size)
        self.pitch_emb = nn.Embedding(self.num_pitch, self.pitch_emb_size)

        # LSTM for chord processing
        lstm_input = self.chord_emb_size
        self.chord_lstm = nn.LSTM(lstm_input, self.chord_hidden, num_layers=1,
                                  batch_first=True, bidirectional=True)
        
        # Positional encodings
        self.rhythm_pos_enc = DynamicPositionEmbedding(self.rhythm_hidden, self.max_len)
        self.pos_encoding = DynamicPositionEmbedding(self.hidden_dim, self.max_len)

        # Dropout
        self.emb_dropout = nn.Dropout(input_dropout)

        # Decoding layers
        rhythm_params = (
            2 * self.chord_hidden + self.rhythm_emb_size,
            self.rhythm_hidden,
            key_dim // 4,
            value_dim // 4,
            num_heads,
            self.max_len,
            False,  # include succeeding elements' positional embedding
            layer_dropout,
            attention_dropout
        )
        self.rhythm_decoder = nn.ModuleList([
            SelfAttentionBlock(*rhythm_params) for _ in range(num_layers)
        ])
        
        pitch_params = (
            2 * self.pitch_emb_size,
            self.hidden_dim,
            key_dim,
            value_dim,
            num_heads,
            self.max_len,
            True,  # preceding only
            layer_dropout,
            attention_dropout
        )
        self.pitch_decoder = nn.ModuleList([
            SelfAttentionBlock(*pitch_params) for _ in range(num_layers)
        ])

        # Output layers
        self.rhythm_outlayer = nn.Linear(self.rhythm_hidden, self.num_rhythm)
        self.pitch_outlayer = nn.Linear(self.hidden_dim, self.num_pitch)
        self.log_softmax = nn.LogSoftmax(dim=-1)

        # Constraint Programming integration
        self.cp = CP(cp, frame_per_bar=self.frame_per_bar)

    def init_lstm_hidden(self, batch_size):
        """Initialize LSTM hidden and cell states."""
        h0 = Variable(torch.zeros(2, batch_size, self.chord_hidden))
        c0 = Variable(torch.zeros(2, batch_size, self.chord_hidden))
        return (h0, c0)

    def forward(self, rhythm, pitch, chord, attention_map=False, rhythm_only=False):
        """
        Forward pass of the model, which processes both rhythm and pitch patterns conditioned on chord progressions.
        
        Args:
            rhythm: Rhythm sequence [batch_size, time_len + 1]
            pitch: Pitch sequence [batch_size, time_len]
            chord: Chord sequence [batch_size, time_len + 1]
            attention_map: Whether to return attention weights
            rhythm_only: Whether to only process rhythm
            
        Returns:
            Dictionary containing rhythm and pitch outputs, optionally attention weights
        """
        # Process chord information
        chord_hidden = self.chord_forward(chord)

        # Rhythm decoding
        rhythm_dec_result = self.rhythm_forward(rhythm[:, :-1], chord_hidden, attention_map, masking=True)
        rhythm_out = self.rhythm_outlayer(rhythm_dec_result['output'])
        rhythm_out = self.log_softmax(rhythm_out)
        result = {'rhythm': rhythm_out}

        if not rhythm_only:
            # Rhythm encoding
            rhythm_enc_result = self.rhythm_forward(rhythm[:, 1:], chord_hidden, attention_map, masking=False)
            rhythm_emb = rhythm_enc_result['output']
            pitch_emb = self.pitch_emb(pitch)
            emb = torch.cat([pitch_emb, chord_hidden[0], chord_hidden[1], rhythm_emb], -1)
            emb *= torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float))
            
            # Pitch processing
            pitch_output = self.pitch_forward(emb, attention_map)
            result['pitch'] = pitch_output['output']

            if attention_map:
                result['weights_rdec'] = rhythm_dec_result['weights']
                result['weights_renc'] = rhythm_enc_result['weights']
                result['weights_pitch'] = pitch_output['weights']
        
        return result

    def chord_forward(self, chord):
        """Process chord information through LSTM."""
        size = chord.size()
        chord_emb = torch.matmul(chord.float(), self.chord_emb)
        
        # Initialize LSTM states
        h0, c0 = self.init_lstm_hidden(size[0])
        
        # LSTM forward pass
        self.chord_lstm.flatten_parameters()
        chord_out, _ = self.chord_lstm(chord_emb, (h0.to(chord.device), c0.to(chord.device)))
        
        # Split bidirectional output
        chord_for = chord_out[:, 1:, :self.chord_hidden]
        chord_back = chord_out[:, 1:, self.chord_hidden:]
        
        return chord_for, chord_back
    
    def rhythm_forward(self, rhythm, chord_hidden, attention_map=False, masking=True):
        """Process rhythm information through transformer layers."""
        rhythm_emb = self.rhythm_emb(rhythm)
        rhythm_emb = torch.cat([rhythm_emb, chord_hidden[0], chord_hidden[1]], -1)
        rhythm_emb *= torch.sqrt(torch.tensor(self.rhythm_hidden, dtype=torch.float))
        rhythm_emb = self.rhythm_pos_enc(rhythm_emb)
        rhythm_emb = self.emb_dropout(rhythm_emb)
        
        weights = []
        for _, layer in enumerate(self.rhythm_decoder):
            result = layer(rhythm_emb, attention_map, masking)
            rhythm_emb = result['output']
            if attention_map:
                weights.append(result['weight']) 
        
        result = {'output': rhythm_emb}
        if attention_map:
            result['weights'] = weights
        
        return result

    def pitch_forward(self, pitch_emb, attention_map=False, masking=True):
        """Process pitch information through transformer layers."""
        emb = self.pos_encoding(pitch_emb)
        emb = self.emb_dropout(emb)

        pitch_weights = []
        for _, layer in enumerate(self.pitch_decoder):
            pitch_result = layer(emb, attention_map, masking)
            emb = pitch_result['output']
            if attention_map:
                pitch_weights.append(pitch_result['weight'])

        # Output layer
        output = self.pitch_outlayer(emb)
        output = self.log_softmax(output)
        
        result = {'output': output}
        if attention_map:
            result['weights'] = pitch_weights
        
        return result

    def sampling(self, prime_rhythm, prime_pitch, chord, topk=None, attention_map=False):
        """
        Generate melody samples using pure CMT (no constraint programming).
        
        Args:
            prime_rhythm: Initial rhythm sequence
            prime_pitch: Initial pitch sequence  
            chord: Chord progression
            topk: Top-k sampling parameter
            attention_map: Whether to return attention weights
            
        Returns:
            Dictionary with generated rhythm and pitch sequences
        """
        chord_hidden = self.chord_forward(chord)
        batch_size = prime_pitch.size(0)
        
        # Generate rhythm using CMT
        pad_length = self.max_len - prime_rhythm.size(1)
        rhythm_pad = torch.zeros([batch_size, pad_length], dtype=torch.long).to(prime_rhythm.device)
        rhythm_result = torch.cat([prime_rhythm, rhythm_pad], dim=1)
        
        for i in range(prime_rhythm.size(1), self.max_len):
            rhythm_dec_result = self.rhythm_forward(rhythm_result, chord_hidden, attention_map, masking=True)
            rhythm_out = self.rhythm_outlayer(rhythm_dec_result['output'])
            rhythm_out = self.log_softmax(rhythm_out)
            
            if topk is None:
                idx = torch.argmax(rhythm_out[:, i - 1, :], dim=1)
            else:
                topk_probs, topk_idxs = torch.topk(rhythm_out[:, i - 1, :], 3, dim=-1)
                probs = F.softmax(topk_probs, dim=-1)
                # if i == 0:
                #     logger.info(f"Token {i} ------ CMT rhythm sampling probs: {probs}")
                # logger.info(f"Token {i} ------ CMT rhythm topk_idxs: {topk_idxs}")
                # logger.info(f"Token {i} ------ CMT rhythm topk_probs: {topk_probs}")
                # logger.info(f"Token {i} ------ CMT rhythm sampling probs: {probs}")
                sampled_idx = torch.multinomial(probs, 1)
                idx = torch.gather(topk_idxs, 1, sampled_idx).squeeze()
            
            rhythm_result[:, i] = idx
        
        # Rhythm encoding (needed for pitch generation)
        rhythm_dict = self.rhythm_forward(rhythm_result, chord_hidden, attention_map, masking=True)
        rhythm_out = self.rhythm_outlayer(rhythm_dict['output'])
        rhythm_out = self.log_softmax(rhythm_out)
        idx = torch.argmax(rhythm_out[:, -1, :], dim=1)
        rhythm_temp = torch.cat([rhythm_result[:, 1:], idx.unsqueeze(-1)], dim=1)
        rhythm_enc_dict = self.rhythm_forward(rhythm_temp, chord_hidden, attention_map, masking=False)
        rhythm_emb = rhythm_enc_dict['output']
        
        # Generate pitch using CMT
        pad_length = self.max_len - prime_pitch.size(1)
        pitch_pad = torch.ones([batch_size, pad_length], dtype=torch.long).to(prime_pitch.device)
        pitch_pad *= (self.num_pitch - 1)
        pitch_result = torch.cat([prime_pitch, pitch_pad], dim=1)
        
        for i in range(prime_pitch.size(1), self.max_len):
            pitch_emb = self.pitch_emb(pitch_result)
            emb = torch.cat([pitch_emb, chord_hidden[0], chord_hidden[1], rhythm_emb], -1)
            emb *= torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float))
            pitch_dict = self.pitch_forward(emb, attention_map)
            
            if topk is None:
                idx = torch.argmax(pitch_dict['output'][:, i - 1, :], dim=1)
            else:
                topk_probs, topk_idxs = torch.topk(pitch_dict['output'][:, i - 1, :], topk, dim=-1)
                idx = torch.gather(topk_idxs, 1, torch.multinomial(F.softmax(topk_probs, dim=-1), 1)).squeeze()
            
            pitch_result[:, i] = idx
        
        result = {'rhythm': rhythm_result, 
                  'pitch': pitch_result}
        if attention_map:
            result['weights_rdec'] = rhythm_dict['weights']
            result['weights_renc'] = rhythm_enc_dict['weights']
            result['weights_pitch'] = pitch_dict['weights']
        
        return result

    def sampling_with_cp(self, prime_rhythm, prime_pitch, chord, epoch, song_name, sample_key, sample_number, seed, topk=None, attention_map=False):
        """
        Generate melody samples using constraint programming (CP) integration.
        
        This method always uses CP for both rhythm and pitch generation.
        
        Args:
            prime_rhythm: Initial rhythm sequence
            prime_pitch: Initial pitch sequence  
            chord: Chord progression
            epoch: Current epoch
            sample_keys: Array of musical keys for sampling
            seed: Random seed for CP solver
            num_samples: Number of samples to generate
            topk: Top-k sampling parameter (unused for CP)
            attention_map: Whether to return attention weights
            
        Returns:
            Dictionary with generated rhythm and pitch sequences
        """
        
        # ============================================== RHYTHM GENERATION WITH CP ==============================================
        logger.info("Generating rhythm with CP constraints...")
        
        # Save model state for JEP access
        with open('model.pkl', 'wb') as f:
            dill.dump(self, f)
        with open('chord.pkl', 'wb') as f:
            dill.dump(chord, f)
        with open('prime_rhythm.pkl', 'wb') as f:
            dill.dump(prime_rhythm, f)
        
        chords_operations.chords_conversion(chord, sample_key)
        preparing_constraints.get_constraints_info(song_name, sample_number, seed) 
        # Go to CPBP directory
        current_dir = os.getcwd()
        os.chdir(self.cp.minicpbp_working_dir)
        
        cp_model_name = self.cp.config['rhythm']['model']['name']
        filename = f'{song_name}_cp_sample{sample_number}_{seed}'
        # Construire la commande pour gérer les chemins avec espaces
        cmd = [self.cp.java_exe] + self.cp.jvm_opts + ['-cp', self.cp.classpath, f'minicpbp.examples.{cp_model_name}', str(seed), filename]
        
        # Avec conda: Set PYTHONHOME to conda environment so JEP can find Python modules  
        env = os.environ.copy()
        python_home = sys.prefix  # This is the conda environment path
        env['PYTHONHOME'] = python_home    
        logger.info(f"Running CP rhythm solver: {' '.join(cmd)}")
        logger.info(f"PYTHONHOME set to: {python_home}")
        
        # Java exécuté
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                universal_newlines=True, env=env)
        
        # Go back to original directory
        os.chdir(current_dir)
        
        # Initialize rhythm result
        batch_size = prime_rhythm.size(0)
        pad_length = self.max_len - prime_rhythm.size(1)
        rhythm_pad = torch.zeros([batch_size, pad_length], dtype=torch.long).to(prime_rhythm.device)
        rhythm_result = torch.cat([prime_rhythm, rhythm_pad], dim=1)
        
        if process.returncode != 0:
            error_msg = f"Return code: {process.returncode}\n"
            if process.stderr:
                error_msg += f"STDERR: {process.stderr}\n"
            if process.stdout:
                error_msg += f"STDOUT: {process.stdout}\n"
            logger.error(f'Java MiniCPBP rhythm failed: {error_msg}')
            raise RuntimeError(f"CP rhythm generation failed: {error_msg}")
        else:
            logger.info(f'CP rhythm generation succeeded')
            with open(os.path.join(self.cp.minicpbp_music_path, 'results_rhythm.txt'), 'r') as f:
                line = f.readline()
                tokens = line.split()
                for j in range(self.max_len):
                    # Convert float string (ex: '0.0') to int
                    rhythm_result[:, j] = int(float(tokens[j]))
        
              
        # ============================================== PITCH GENERATION WITH CP ==============================================
        logger.info("Generating pitch with CP constraints...")
        
        # Save for JEP access
        with open('prime_pitch.pkl', 'wb') as f:
            dill.dump(prime_pitch, f)
        with open('rhythm_result.pkl', 'wb') as f:
            dill.dump(rhythm_result, f)
        
        
        # Go to CPBP directory
        current_dir = os.getcwd()
        os.chdir(self.cp.minicpbp_working_dir)
        
        cp_model_name = self.cp.config['pitch']['model']['name']
        # k = self.cp.config['pitch']['model']['k']
        
        # Construire la commande pour gérer les chemins avec espaces
        cmd = [self.cp.java_exe] + self.cp.jvm_opts + ['-cp', self.cp.classpath, f'minicpbp.examples.{cp_model_name}', str(seed), str(sample_key), filename]
        
        # Avec conda: Set PYTHONHOME to conda environment so JEP can find Python modules  
        env = os.environ.copy()
        python_home = sys.prefix  # This is the conda environment path
        env['PYTHONHOME'] = python_home
        
        logger.info(f"Running CP pitch solver: {' '.join(cmd)}")
        logger.info(f"PYTHONHOME set to: {python_home}")
        
        # Java exécuté
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                universal_newlines=True, env=env)
        return_code = process.returncode                   
        
        # Go back to original directory
        os.chdir(current_dir)
        
        # Initialize pitch result
        pitch_pad = torch.zeros([batch_size, pad_length], dtype=torch.long).to(prime_pitch.device)
        pitch_result = torch.cat([prime_pitch, pitch_pad], dim=1)
        
        if process.returncode != 0:
            error_msg = f"Return code: {process.returncode}\n"
            if process.stderr:
                error_msg += f"STDERR: {process.stderr}\n"
            if process.stdout:
                error_msg += f"STDOUT: {process.stdout}\n"
            logger.error(f'Java MiniCPBP pitch failed: {error_msg}')
            raise RuntimeError(f"CP pitch generation failed: {error_msg}")
        else:
            logger.info(f'CP pitch generation succeeded')
            with open(os.path.join(self.cp.minicpbp_music_path, 'results_pitch.txt'), 'r') as f:
                line = f.readline()
                tokens = line.split()
                for j in range(self.max_len):
                    # Convert float string (ex: '0.0') to int
                    pitch_result[:, j] = int(float(tokens[j]))
        
        # Return results
        result = {'rhythm': rhythm_result, 'pitch': pitch_result}
        
        # if attention_map:
        #     result['weights_rdec'] = rhythm_dict['weights']
        #     result['weights_renc'] = rhythm_enc_dict['weights']
        #     result['weights_pitch'] = pitch_dict['weights']

        return result
