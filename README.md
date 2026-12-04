
<p align="center">
  <img src="https://github.com/AdhyaSuman/DTECT/blob/main/assets/Logo_light.png" width="200"/>
</p>


## 👋 Introduction

> **DTECT (Dynamic Topic Explorer & Context Tracker)** is an end-to-end, open-source system designed to streamline the entire process of dynamic topic modeling.

DTECT does not propose a new topic model. It is a **model-agnostic platform**: any model that produces a temporal topic–word tensor `β ∈ ℝ^{T×K×V}` (T time steps, K topics, V vocabulary words) can be evaluated with the same temporal metrics and explored with the same interpretation tools.

**Supported models:** DTM, DETM, CFDTM, and BERTopic.

**Features:**
- Preprocessing of timestamped corpora (OCTIS-based)
- Training and evaluation with temporal metrics: Temporal Topic Coherence (TTC), Temporal Topic Smoothness (TTS), Temporal Topic Quality (TTQ)
- LLM-based topic labeling
- Detection of temporally informative words, with trend plots
- Word–timestamp document retrieval with highlighting
- LLM-based summarization of the retrieved documents
- A chat assistant grounded in the retrieved documents

-----

## 🚀 Live Demo & Video

  * **Interactive Demo:** Try DTECT live on Hugging Face Spaces\!

      * [https://huggingface.co/spaces/AdhyaSuman/DTECT](https://huggingface.co/spaces/AdhyaSuman/DTECT)

* **Demo Video:** Watch a walkthrough of DTECT's features.



    [![Watch the Demo Video](https://img.youtube.com/vi/B8nNfxFoJAU/0.jpg)](https://www.youtube.com/watch?v=B8nNfxFoJAU)

-----

## ⚙️ Running DTECT Locally

```bash
git clone https://github.com/AdhyaSuman/DTECT.git
cd DTECT
pip install -r requirements.txt
streamlit run app/ui.py
```

### LLM providers and API keys

DTECT uses an LLM for topic labeling, summarization, and chat. Three providers are supported:

| Provider | Models (the first is the default) | Environment variable |
|---|---|---|
| OpenAI | `gpt-6-luna`, `gpt-6-sol` | `OPENAI_API_KEY` |
| Anthropic | `claude-haiku-5-5`, `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini-3.5-flash-lite`, `gemini-3.6-flash` | `GEMINI_API_KEY` |

Set the key for the provider you want to use before starting the app, for example:

```bash
export OPENAI_API_KEY=...
```

If no key is set, the app asks for one in the interface. Never commit API keys to the repository.

All six models were tested with DTECT. Some reject `temperature=0`, so DTECT applies the settings each model accepts (see `MODEL_SETTINGS` in `backend/llm/llm_router.py`). Summaries respect a per-model input-token budget: if not all selected documents fit, the app tells you how many it used. To check your keys and the models, run:

```bash
python -B scripts/test_llms.py
```

Providers retire older models over time, so the model list may need updating. The figures in the paper were produced with `gpt-4.1-nano` at temperature 0; that model has since been retired.

-----

## 💻 Code Examples

### DTECT Preprocessing Pipeline

Here is an example of how to use the DTECT preprocessing pipeline for a custom dataset:

```python
from backend.datasets.preprocess import Preprocessor
from nltk.corpus import stopwords
import os

dataset_dir = '../data/Sample_data/'
stop_words = stopwords.words('english')

preprocessor = Preprocessor(
    docs_jsonl_path=dataset_dir + 'docs.jsonl',
    output_folder=os.path.join(dataset_dir, 'processed'),
    use_partition=False,
    min_count_bigram=5,
    threshold_bigram=20,
    remove_punctuation=True,
    lemmatize=True,
    stopword_list=stop_words,
    min_chars=3,
    min_words_docs=3,
)
preprocessor.preprocess()
```

### Training and Evaluation Pipeline (with CFDTM)

This snippet shows an example of the training and evaluation pipeline using the CFDTM model:

```python
from backend.datasets import dynamic_dataset
from backend.models.CFDTM.CFDTM import CFDTM
from backend.models.dynamic_trainer import DynamicTrainer
from backend.evaluation.eval import TopicQualityAssessor

# Load dataset
data = dynamic_dataset.DynamicDataset('../data/Sample_data/processed')

# Initialize model
model = CFDTM(
    vocab_size=data.vocab_size,
    num_times=data.num_times,
    num_topics=20,
    pretrained_WE=data.pretrained_WE,
    train_time_wordfreq=data.train_time_wordfreq
).to("cuda")

# Train model
trainer = DynamicTrainer(model, data)
top_words, _ = trainer.train()
top_words_list = [[topic.split() for topic in timestamp] for timestamp in top_words]
train_corpus = [doc.split() for doc in data.train_texts]

# Evaluation
assessor = TopicQualityAssessor(
    topics=top_words_list,
    train_texts=train_corpus,
    topn=10,
    coherence_type='c_npmi'
)
summary = assessor.get_dtq_summary()
```

### Training and Evaluation Pipeline (with BERTopic)

For BERTopic, DTECT builds the same topic–word tensor from BERTopic's own dynamic representation (`topics_over_time`): `β[t, k, :]` is the c-TF-IDF vector of topic `k` over its documents at time `t`, restricted to the dataset vocabulary and normalized to sum to one. The script below trains BERTopic for one or more values of K, evaluates each run with the same metrics as the other models, and saves the β of the K with the best TTC to `data/<dataset>/BERTopic/beta.npy`.

```bash
# 1. Map each preprocessed document back to its raw text (BERTopic embeds raw text)
python scripts/align_raw_docs.py <dataset>

# 2. Train, evaluate, and select K by TTC (a GPU is recommended for the embeddings)
python scripts/run_bertopic.py --datasets <dataset> --ks 20 50 100
```

Settings: BERTopic 0.17.4 with its default dynamic configuration, the `all-MiniLM-L6-v2` encoder (documents longer than 256 tokens are split into chunks whose embeddings are averaged), and k-means clustering so that exactly K topics are produced. All runs are logged in `results/BERTopic/`, including runtimes, settings, and hardware.

The app loads `beta.npy`, or `beta.npz` (array name `beta`) if no `beta.npy` exists. The hosted demo uses compressed `beta.npz` files.

---

## 📁 Repository Structure

```
├── app
│   └── ui.py
├── assets
├── backend
│   ├── datasets
│   ├── evaluation
│   ├── inference
│   ├── llm
│   ├── llm_utils
│   └── models
├── data
│   └── Sample_data
├── scripts
│   ├── align_raw_docs.py        # map preprocessed documents to raw texts (for BERTopic)
│   ├── run_bertopic.py          # train and evaluate BERTopic, select K by TTC
│   ├── build_label_cache.py     # precompute LLM topic labels
│   ├── update_length_stats.py   # regenerate document-length statistics
│   ├── test_llms.py             # check API keys and LLM models
│   └── deploy_space.py          # deploy to the Hugging Face Space (maintainers)
├── environment.yml
├── LICENSE
├── main.py
└── requirements.txt
```

-----

## 📚 Supporting Resources

We list below the datasets, codebases, and evaluation resources referenced or integrated into DTECT:

#### Datasets

- [ACL Anthology](https://aclanthology.org/)
- [UN General Debates](https://www.kaggle.com/datasets/unitednations/un-general-debates)
- [TCPD-IPD Finance](https://tcpd.ashoka.edu.in/question-hour/)

#### Dynamic Topic Modeling Codebases

- [DTM](https://github.com/bobxwu/TopMost/blob/main/topmost/trainers/dynamic/DTM_trainer.py)
- [DETM](https://github.com/bobxwu/TopMost/blob/main/topmost/models/dynamic/DETM.py)
- [CFDTM](https://github.com/bobxwu/TopMost/tree/main/topmost/models/dynamic/CFDTM)
- [BERTopic](https://github.com/MaartenGr/BERTopic)

#### Preprocessing Toolkit

- [OCTIS](https://github.com/MIND-Lab/OCTIS)

#### Evaluation Metrics

  * **Evaluating Dynamic Topic Models:** [https://github.com/CharuJames/Evaluating-Dynamic-Topic-Models](https://github.com/CharuJames/Evaluating-Dynamic-Topic-Models)

---

## 🙏 Acknowledgements

We would like to acknowledge the following open-source projects that were instrumental in the development of DTECT:

> 🔍 **TopMost Toolkit**
> [https://github.com/bobxwu/TopMost](https://github.com/bobxwu/TopMost)
> 📌 **Reference:** Xiaobao Wu, Fengjun Pan, and Anh Tuan Luu. 2024. *Towards the TopMost: A Topic Modeling System Toolkit*. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations), pages 31–41, Bangkok, Thailand. Association for Computational Linguistics.

<br>

> 📦 **OCTIS**
> [https://github.com/MIND-Lab/OCTIS](https://github.com/MIND-Lab/OCTIS)
> 📌 **Reference:** Silvia Terragni, Elisabetta Fersini, Bruno Giovanni Galuzzi, Pietro Tropeano, and Antonio Candelieri. 2021. *OCTIS: Comparing and Optimizing Topic Models is Simple!*. In Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations, pages 263–270, Online. Association for Computational Linguistics.

<br>

> 🧩 **BERTopic**
> [https://github.com/MaartenGr/BERTopic](https://github.com/MaartenGr/BERTopic)
> 📌 **Reference:** Maarten Grootendorst. 2022. *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*. arXiv preprint arXiv:2203.05794.

### 📌 BibTeX

If you use DTECT, please cite:

```bibtex
@inproceedings{adhya2026dtect,
      title={{DTECT}: Dynamic Topic Explorer \& Context Tracker},
      author={Adhya, Suman and Sanyal, Debarshi Kumar},
      booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (Demonstration Track)},
      year={2026},
      url={https://ojs.aaai.org/index.php/AAAI/article/view/42333}
}
```

An extended preprint is available on arXiv:

```bibtex
@misc{adhya2025dtect,
      title={{DTECT}: Dynamic Topic Explorer \& Context Tracker},
      author={Suman Adhya and Debarshi Kumar Sanyal},
      year={2025},
      eprint={2507.07910},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.07910},
}
```
