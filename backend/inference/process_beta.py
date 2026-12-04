import numpy as np
import json
import os

BETA_FILENAMES = ("beta.npy", "beta.npz")   # in order of preference


def find_beta_file(model_dir: str):
    """Path of the model's beta file: beta.npy if present, else beta.npz (array "beta"), else None."""
    for name in BETA_FILENAMES:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            return path
    return None


def load_beta_matrix(beta_path: str, vocab_path: str):
    """
    Loads the beta matrix (T x K x V) and vocab list.

    beta_path may be a .npy file or a .npz archive (np.savez_compressed) holding
    the array under the name "beta".

    Returns:
        beta: np.ndarray of shape (T, K, V)
        vocab: list of words
    """
    if beta_path.endswith(".npz"):
        with np.load(beta_path) as archive:
            beta = archive["beta"]  # shape: T x K x V
    else:
        beta = np.load(beta_path)  # shape: T x K x V
    with open(vocab_path, 'r') as f:
        vocab = [line.strip() for line in f.readlines()]
    return beta, vocab

def get_top_words_at_time(beta, vocab, topic_id, time, top_n):
    topic_beta = beta[time, topic_id, :]
    top_indices = topic_beta.argsort()[-top_n:][::-1]
    return [vocab[i] for i in top_indices]

def get_top_words_over_time(beta, vocab, topic_id, top_n):
    topic_beta = beta[:, topic_id, :]
    mean_beta = topic_beta.mean(axis=0)
    top_indices = mean_beta.argsort()[-top_n:][::-1]
    return [vocab[i] for i in top_indices]

def load_time_labels(time2id_path):
    with open(time2id_path, 'r') as f:
        time2id = json.load(f)
    # Invert and sort by id
    id2time = {v: k for k, v in time2id.items()}
    return [id2time[i] for i in sorted(id2time)]