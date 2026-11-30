#!/usr/bin/env python
"""Build the tiny transformer NER model wheels used by the safetensors tests.

The tests need a real spaCy model wheel with a spacy-transformers component,
because that is where the pickled weights are that the converter has to handle.
Published transformer models are hundreds of MB, so this script trains a
purpose-built one instead: a randomly initialised 2-layer BERT (hidden size 32)
with a word-level vocabulary, plus an NER component that memorises the PLACE
and PERSON entities in the sentences below. The wheel is a few hundred kB.

It writes four files:

  en_test_trf_place-1.0.0-py3-none-any.whl
      the model, packaged with `spacy package`, as users get it from Hugging Face
  en_test_trf_place.zip
      the same pipeline as a zipped model folder (en_test_trf_place/config.cfg, ...)
      including its README.md, as in a downloaded Hugging Face model repository
  en_test_trf_place.safetensors
      the same model converted with spacy_safetensors.py
  custom_code_model.whl
      the same wheel with a component factory that only custom code in the wheel
      would provide; the converter must refuse it

Regenerate with spaCy 3.8 and spacy-transformers 1.4 (the tool's requirements):

    pip install "spacy==3.8.16" "spacy-transformers==1.4.0" "transformers<4.53.3" safetensors build
    python test-data/build_test_trf_model.py test-data
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import spacy
import torch
from spacy.training import Example
from transformers import BertConfig, BertModel, BertTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import spacy_safetensors  # noqa: E402,I100,I202

TRAIN = [
    ("John Smith sailed from Bristol to Smyrna in 1789 .", [("John Smith", "PERSON"), ("Bristol", "PLACE"), ("Smyrna", "PLACE")]),
    ("Mary Jones lived in Edinburgh before moving to Calcutta .", [("Mary Jones", "PERSON"), ("Edinburgh", "PLACE"), ("Calcutta", "PLACE")]),
    ("The letters were sent from Constantinople to Venice .", [("Constantinople", "PLACE"), ("Venice", "PLACE")]),
    ("He wrote a long report about the harvest .", []),
]
NAME, VERSION = "test_trf_place", "1.0.0"

CONFIG = """
[nlp]
lang = "en"
pipeline = ["transformer","ner"]
batch_size = 8

[components]

[components.transformer]
factory = "transformer"
max_batch_items = 4096

[components.transformer.model]
@architectures = "spacy-transformers.TransformerModel.v3"
name = "tiny-bert"
mixed_precision = false

[components.transformer.model.get_spans]
@span_getters = "spacy-transformers.strided_spans.v1"
window = 64
stride = 48

[components.transformer.model.tokenizer_config]
use_fast = true

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 32
maxout_pieces = 2
use_upper = false

[components.ner.model.tok2vec]
@architectures = "spacy-transformers.TransformerListener.v1"
grad_factor = 1.0
upstream = "*"

[components.ner.model.tok2vec.pooling]
@layers = "reduce_mean.v1"
"""


def make_tiny_bert(path):
    words = sorted({w.lower() for text, _ in TRAIN for w in text.split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    path.mkdir()
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True).save_pretrained(path)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=128)
    BertModel(config).save_pretrained(path)


def train(workdir):
    random.seed(0)
    torch.manual_seed(0)
    spacy.util.fix_random_seed(0)
    make_tiny_bert(workdir / "tiny-bert")
    os.chdir(workdir)  # the config refers to the HF model by the relative name "tiny-bert"
    nlp = spacy.util.load_model_from_config(spacy.util.load_config_from_str(CONFIG), auto_fill=True)
    examples = []
    for text, ents in TRAIN:
        doc = nlp.make_doc(text)
        spans = [doc.char_span(text.index(t), text.index(t) + len(t), label=label) for t, label in ents]
        examples.append(Example.from_dict(doc, {"entities": [(s.start_char, s.end_char, s.label_) for s in spans]}))
    optimizer = nlp.initialize(lambda: examples)
    optimizer.learn_rate = 0.001
    for i in range(300):
        random.shuffle(examples)
        losses = nlp.update(examples, sgd=optimizer, drop=0.0)
    print(f"final losses: {losses}")
    for text, ents in TRAIN:
        got = [(e.text, e.label_) for e in nlp(text).ents]
        assert got == ents, (text, got)
    nlp.meta.update({"name": NAME, "version": VERSION, "license": "MIT",
                     "description": "Tiny transformer NER model for Galaxy tool tests"})
    nlp.to_disk(workdir / "model")


def main(out_dir):
    out_dir = Path(out_dir).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train(tmp)
        (tmp / "pkg").mkdir()
        subprocess.run([sys.executable, "-m", "spacy", "package", str(tmp / "model"), str(tmp / "pkg"),
                        "--build", "wheel", "--force"], check=True)
        wheel = next((tmp / "pkg").glob("**/*.whl"))
        good = out_dir / wheel.name
        shutil.copy(wheel, good)

    spacy_safetensors.convert(str(good), str(out_dir / f"en_{NAME}.safetensors"))

    # Same wheel, but one component needs a factory that only the wheel's own code
    # would register.
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(out_dir / "custom_code_model.whl", "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename.endswith("/config.cfg"):
                data = data.replace(b'factory = "ner"', b'factory = "custom_ner"')
            dst.writestr(info, data)
    # The pipeline folder zipped on its own, like a downloaded model repository.
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(out_dir / f"en_{NAME}.zip", "w", zipfile.ZIP_DEFLATED) as dst:
        root = next(n for n in src.namelist() if n.endswith("/config.cfg") and n.count("/") == 2)[:-len("config.cfg")]
        for info in src.infolist():
            if info.filename.startswith(root):
                dst.writestr(f"en_{NAME}/" + info.filename[len(root):], src.read(info))
    print(f"wrote {good.name}, en_{NAME}.zip, en_{NAME}.safetensors, custom_code_model.whl to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1])
