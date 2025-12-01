import torch
import torch.nn as nn
import torch.nn.functional as F
import chords_operations
import preparing_constraints

import random
import dill
import numpy as np
from datetime import datetime



def set_seed(seed):
    if seed > 0:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        random.seed(seed)

def initialization(seed):
    set_seed(seed)
    dill.detect.trace(True)
    dill.dump_session()
    # Load model (CMT class deserialize)
    with open('model.pkl', 'rb') as f:
        model = dill.load(f)
    with open('chord.pkl', 'rb') as f:
        chord = dill.load(f)
    with open('prime_rhythm.pkl', 'rb') as f:
        prime_rhythm = dill.load(f)
    
    return initialize_model(model, chord, prime_rhythm)

def initialize_model(model, chord, prime_rhythm):
    
    chord_hidden = model.chord_forward(chord)
    
    # Debug: Log prime_rhythm information
    with open('debug_idx.txt', 'a') as file:
        file.write(f"\n=== INITIALIZE_MODEL DEBUG ===\n")
        file.write(f"\nStart time: {datetime.now()}\n")
            
    batch_size = prime_rhythm.size(0)
    pad_length = model.max_len - prime_rhythm.size(1)
    rhythm_pad = torch.zeros([batch_size, pad_length], dtype=torch.long).to(prime_rhythm.device)
    rhythm_result = torch.cat([prime_rhythm, rhythm_pad], dim=1)
    
    # with open('debug_idx.txt', 'a') as file:
    #     file.write("chord_hidden: " + str(now))
    #     file.write(str(chord_hidden)+"\n")
    
    return (model, rhythm_result, chord_hidden)

# def initialize_constraints_info(chord, sample_key):
#     chords_operations.chords_conversion(chord, sample_key)
#     preparing_constraints.get_constraints_info()

def get_nb_samples(rhythm_result):
    return int(rhythm_result.shape[0])

def decoding_rhythm(model, iteration, rhythm_result, chord_hidden, seed):
    rhythm_dec_result = model.rhythm_forward(rhythm_result, chord_hidden, attention_map=False, masking=True)
    
    rhythm_out = model.rhythm_outlayer(rhythm_dec_result['output'])
    
    rhythm_out = model.log_softmax(rhythm_out)
    with open('debug_idx.txt', 'a') as file:
        file.write(f'\n=== SAMPLING_RHYTHM_TOKEN token {iteration} ===\n')
        
    # TOUJOURS utiliser iteration - 1. 
    # top3_probs, top3_idxs = torch.topk(rhythm_out[:, iteration-1, :], 3, dim=-1)
    cmt_probs = F.softmax(rhythm_out[:, iteration-1, :], dim=-1)

    # cmt_probs = torch.zeros_like(probs)
    # cmt_probs.scatter_(1, top3_idxs, probs)
    # cmt_probs = rhythm_out[:, iteration-1, :]
    with open('debug_idx.txt', 'a') as file:
        file.write("cmt_probs: ")
        file.write(str(cmt_probs)+"\n")
        
    return(cmt_probs) #top3_idxs)

def get_single_CMT_prob(cmt_probs, nbSample, i):
    p = cmt_probs[nbSample].tolist()
    return p[i]

# def get_single_fixed_token(rhythm_result, nbSample, i):
#     t = rhythm_result[nbSample].tolist()
#     return int(t[i])
    
# def cmt_sample(rhythm_out):
#     top3_probs, top3_idxs = torch.topk(rhythm_out[:, i - 1, :], 3, dim=-1)
#     idx = torch.gather(top3_idxs, 1, torch.multinomial(F.softmax(top3_probs, dim=-1), 1)).squeeze()

def sample_token(iteration, marginals, cmt_probs, rhythm_result, seed):
    # Use the same device as rhythm_result (automatically handles CPU/CUDA)
    device = rhythm_result.device
    
        
    # top3_idxs = top3_idxs.to('cpu').squeeze()
    # top3_idxs = top3_idxs.unsqueeze(0)
    # top3_idxs = top3_idxs.to(device) #.to('cuda')
    
    cpbp_probs_np = np.zeros(len(marginals))
    for i in range(len(marginals)):
        cpbp_probs_np[i] = marginals[i]
    cpbp_probs = torch.tensor(cpbp_probs_np).unsqueeze(0)
    cpbp_probs = cpbp_probs.to(device)
    
    if iteration == 0:
        # Empty the file
        with open('debug_idx.txt', 'w') as file:
            pass
    
    # On ajoute .squeeze() pcq les probabilités sont déjà dans l'ordre
    sampled_idx = torch.multinomial(cpbp_probs, 1).squeeze() # sampling from marginals of cp solver
    
    # idx = torch.gather(top3_idxs, 1, sampled_idx).squeeze() 
    with open('debug_idx.txt', 'a') as file:
        file.write(f'\nToken {iteration} \nCPBP Marginals: {cpbp_probs}\n')
        file.write(f"CMT CMT probs: {cmt_probs}\n")
        file.write(f"sampled_idx: {sampled_idx}\n")
        
    rhythm_result[:,iteration] = sampled_idx

    with open('debug_idx.txt', 'a') as file:
        file.write(f'\nrhythm_result after update: {rhythm_result}\n')
        
    return(rhythm_result)

def tensor_values_by_index(tensor, index):
    try:
        nptensor = tensor.cpu().numpy()
    except AttributeError:
        nptensor = tensor
    return(float(nptensor[:,index]))

def get_prefixed_rhythm_values(tensor):
    arr = tensor.detach().cpu().numpy().astype(int)
    return arr[0].tolist() if arr.ndim == 2 else arr.tolist()

def initialization_pitch(seed):
    set_seed(seed)

    with open('model.pkl', 'rb') as f:
        model = dill.load(f)
    with open('chord.pkl', 'rb') as f:
        chord = dill.load(f)
    with open('rhythm_result.pkl', 'rb') as f:
        rhythm_result = dill.load(f)
    with open('prime_pitch.pkl', 'rb') as f:
        prime_pitch = dill.load(f)

    rhythm_emb, chord_hidden = get_rhythm_encoding(model, chord, rhythm_result) # from encoder
    pitch_result = initialize_pitch_model(model, prime_pitch)

    return (model, pitch_result, rhythm_result, rhythm_emb, chord_hidden)


def get_rhythm_encoding(model, chord, rhythm_result):
    chord_hidden = model.chord_forward(chord)
    rhythm_dict = model.rhythm_forward(rhythm_result, chord_hidden, attention_map=False, masking=True)
    rhythm_out = model.rhythm_outlayer(rhythm_dict['output'])
    rhythm_out = model.log_softmax(rhythm_out)
    idx = torch.argmax(rhythm_out[:, -1, :], dim=1)
    rhythm_temp = torch.cat([rhythm_result[:, 1:], idx.unsqueeze(-1)], dim=1)
    rhythm_enc_dict = model.rhythm_forward(rhythm_temp, chord_hidden, attention_map=False, masking=False)
    rhythm_emb = rhythm_enc_dict['output']
    
    return rhythm_emb, chord_hidden

def initialize_pitch_model(model, prime_pitch):
    batch_size = prime_pitch.size(0)
    pad_length = model.max_len - prime_pitch.size(1)
    pitch_pad = torch.ones([batch_size, pad_length], dtype=torch.long).to(prime_pitch.device)
    pitch_pad *= (model.num_pitch - 1)
    pitch_result = torch.cat([prime_pitch, pitch_pad], dim=1)
    # pitch_result.tolist()
    return pitch_result

def get_pitch_result_list(pitch_result):
    return pitch_result.tolist()

def get_rhythm_result_list(rhythm_result):
    return rhythm_result.tolist()

def decoding_pitch(model, iteration, pitch_result, chord_hidden, rhythm_emb, seed):
    pitch_emb = model.pitch_emb(pitch_result)
    emb = torch.cat([pitch_emb, chord_hidden[0], chord_hidden[1], rhythm_emb], -1)
    emb *= torch.sqrt(torch.tensor(model.hidden_dim, dtype=torch.float))
    pitch_dict = model.pitch_forward(emb, attention_map=False, masking=True)

    probs = F.softmax(pitch_dict['output'][:, iteration - 1, :], dim=-1)
    
    return probs

def sample_pitch_token(iteration, probs_cp, pitch_result):
    # Use the same device as pitch_result (automatically handles CPU/CUDA)
    device = pitch_result.device
    
    with open('debug_idx.txt', 'a') as file:
        file.write(f"jep_test sample PITCH token\n")
    
    probs_cpbp_np = np.zeros(len(probs_cp))
    for i in range(len(probs_cp)):
        probs_cpbp_np[i] = probs_cp[i]


    with open('debug_idx.txt', 'a') as file:
        file.write(f'marginals miniCPBP : ')
        file.write(str(probs_cpbp_np) + "\n")

    # Add batch dimension like rhythm version does (unsqueeze(0) makes it [1, nbVal])
    probs_cpbp = torch.tensor(probs_cpbp_np).unsqueeze(0)
    probs_cpbp = probs_cpbp.to(device)

    topk_probs, topk_idxs = torch.topk(probs_cpbp, 5, dim=-1)

    with open('debug_idx.txt', 'a') as file:
        file.write(f'\n sampling pitch token at iteration {iteration} \n')
        file.write(str(topk_probs) + " ")
        file.write(str(topk_idxs) + "\n")

    # Sample from topk probabilities and get corresponding index
    # Now with batch dimension, topk_idxs is [1, 5], so dim=1 is correct
    idx = torch.gather(topk_idxs, 1, torch.multinomial(topk_probs, 1)).squeeze()

    with open('debug_idx.txt', 'a') as file:
        file.write(f'idx : {idx} \n')
    pitch_result[:, iteration] = idx
    return(pitch_result)

