"""Recognize a whole user turn locally. No audio, remote lookups or chat history."""

import hashlib
import re
import tomllib
from functools import cache
from pathlib import Path

import numpy as np

_ASSETS = Path(__file__).resolve().parents[1] / ".local" / "signoff"
# sentence-transformers/all-MiniLM-L6-v2, Apache 2.0. Offline only; see README.
_VOCAB_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
_MODEL_SHA256 = "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"


def normal(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _verified(name, digest):
    data = (_ASSETS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unrecognized sign-off model asset")
    return data


class _Intent:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_str(_verified("tokenizer.json", _VOCAB_SHA256).decode())
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            _verified("onnx/model_quint8_avx2.onnx", _MODEL_SHA256), opts, providers=["CPUExecutionProvider"]
        )
        examples = tomllib.loads(Path(__file__).with_suffix(".toml").read_text())
        self.split = len(examples["leaving"])
        self.examples = self.embed(examples["leaving"] + examples["staying"])

    def embed(self, texts):
        tokens = self.tokenizer.encode_batch(list(texts))
        ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
        mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.model.run(["last_hidden_state"], inputs)[0]
        pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def scores(self, text):
        scores = self.examples @ self.embed([text])[0]
        return scores[: self.split].max(), scores[self.split :].max()


@cache
def local_model():
    # Cache weights and reference embeddings only, never callers' words.
    try:
        return _Intent()
    except Exception:  # noqa: BLE001 - optional assets must never disable explicit hangup
        return None


# Remove courtesies only at the edges. A bare acknowledgement isn't a farewell.
_COURTESY = (
    r"(?:(?:hey )?hermes|ok(?:ay)?|alright|all right|well|yeah|yep|great|perfect|please|"
    r"thanks(?: a lot| again| a bunch)?|thank you(?: so much| very much)?|(?:i )?appreciate (?:it|that))"
)
_EDGES = re.compile(rf"^(?:{_COURTESY} )+|(?: {_COURTESY})+$")
# Protect negation, questions, quotations, task completions and changes of mind.
_CONTINUES = re.compile(
    r"\b(?:not|never|almost|nearly|yet|but|except|before|unless|if|when|why|how|where|which|who|"
    r"what|wait|actually|another(?! time)|first|second|next|might|maybe|also|and|from (?!you\b)|"
    r"say|said|saying|mean|word|phrase|translate|spell|tell|"
    r"ask|write|send|play|read|remind|with|after|until|instead|about to|to me|to go to|"
    r"for (?!me\b|now\b|today\b|tonight\b|the day\b)|i want to|dont|didnt|isnt|arent|cant|wont)\b"
    r"|n't\b|^about |\bme (?:good)?bye\b"
)
_BASIC = re.compile(
    r"(?:i(?:'m|m| am)|we(?:'re| are)) (?:(?:all )?(?:done|finished)|all set)(?: here)?(?: for (?:now|today))?"
    r"|that(?:'s|s| is| was) (?:it|all|everything)(?: (?:i|we) (?:need(?:ed)?|wanted)(?: to (?:know|ask))?)?"
    r"(?: for (?:now|today|me))?|(?:good ?)?bye(?: bye)?|hang up|talk to you later|see you later"
)


def natural_signoff(text: str) -> bool:
    """Prefer staying connected when an utterance is ambiguous or incomplete."""
    if (
        not text
        or len(text) > 180
        or any(c in text for c in '?"“”')
        or text.lstrip().startswith(("'", "‘"))
    ):
        return False
    words = " ".join(re.findall(r"\w+(?:'\w+)*", text.casefold().replace("’", "'")))
    if not words or len(words.split()) > 18:
        return False
    core = _EDGES.sub("", words).strip()
    if re.match(r"^(?:no|nope) (?!that|i |we|more questions)", core):
        return False
    core = re.sub(r"^(?:nope |no (?!more )|i (?:think|guess) )", "", core)
    # An ambiguous task cue (including the Goodnight home routine) stays available to Hermes.
    if not core or core in {"good night", "goodnight", "let's finish this"}:
        return False
    if _BASIC.fullmatch(core) or core == "i don't need anything else":
        return True
    if _CONTINUES.search(core) or re.match(
        r"^(?:am|is|are|did|does|do|was|were|will|would|should|could|can) ", core
    ):
        return False
    if re.search(r"\b(?:done|finished|all set) (?!here\b|for (?:now|today)\b|now\b)|\bfor$", core):
        return False
    model = local_model()
    if model is None:
        return False
    try:
        # Require both an absolute match and a clear lead over 'keep talking'.
        leave, stay = model.scores(core)
        return bool(leave >= 0.62 and leave - stay >= 0.12)
    except Exception:  # noqa: BLE001 - uncertainty must not close a call
        return False
