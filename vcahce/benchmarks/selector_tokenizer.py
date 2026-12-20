"""Choose one candidate tokenizer per selector benchmark, before shuffling."""

import csv
import re
from itertools import islice
from pathlib import Path


def resolve_selector_tokenizer(dataset: Path, requested: str | None) -> str:
    if requested and requested != "auto":
        return requested

    # Use a bounded sample so isolated product names and translated examples
    # don't change the tokenizer midway through a run.
    if dataset.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(dataset) as source:
            batch = next(source.iter_batches(batch_size=128, columns=["prompt"]), None)
            prompts = batch.column(0).to_pylist() if batch is not None else []
    else:
        with dataset.open(encoding="utf-8-sig", newline="") as source:
            prompts = [row["prompt"] for row in islice(csv.DictReader(source), 128)]

    chinese = english = 0
    for prompt in prompts:
        if re.search(r"[\u3400-\u9fff]", prompt):
            chinese += 1
        elif re.search(r"[A-Za-z]", prompt):
            english += 1
    return "spacy" if english > chinese else "jieba"


def benchmark_segmenter(module):
    """Match the training CSV/Parquet spaCy path, which parses an entire prompt."""
    def segment(text, *, granularity, word_tokenizer, keep_section, remove_stopwords):
        if word_tokenizer == "spacy" and granularity == "word" and not keep_section:
            stopwords = None
            if remove_stopwords:
                stopwords = module.KEY_SEGMENT_STOPWORDS | module.ENGLISH_KEY_SEGMENT_STOPWORDS
            return module._spacy_phrase_split(text, stopwords, "en_core_web_sm")
        return module.segment_prompt(
            text, granularity=granularity, word_tokenizer=word_tokenizer,
            keep_section=keep_section, remove_stopwords=remove_stopwords,
        )

    return segment


def configure_selector_filter(args, dataset, checkpoint):
    """Use training preprocessing for known runs, even with legacy launcher flags."""
    profile = args.selector_filter_profile
    if profile == "auto":
        parts = set(dataset.parts) | set(checkpoint.parts)
        if "SemBenchmarkClassification" in parts or any(
            p.startswith(("selector_bce_specificity_", "selector_train10000_hardneg_"))
            for p in checkpoint.parts
        ):
            profile = "classification"
        elif any(p.startswith(("english_functionwords_mr_", "distilbart_per_epoch_",
                               "joint_distilbart_", "english_joint_distilbart_"))
                 for p in checkpoint.parts):
            profile = "function-words"
        else:
            profile = "standard"
            if any(p.startswith(("ucloud_bce_fullprompt_", "english_mr_reward_sft_rl_"))
                   for p in checkpoint.parts):
                args.selector_remove_stopwords = True
    args.selector_filter_profile = profile
    if profile in ("classification", "function-words"):
        args.selector_word_tokenizer = "spacy-noun-chunks"
        # The training segmenter owns filtering, including both short-input fallbacks.
        args.selector_remove_stopwords = False
    else:
        args.selector_word_tokenizer = resolve_selector_tokenizer(dataset, args.selector_word_tokenizer)
    print(f"Selector filter profile: {profile}")


# Match entire candidates. Keep common proper-name spellings of homographs.
STOPWORDS = frozenset("""
a an the this that these those my your his her its our their mine yours hers ours theirs
i me you he him she we us they them it myself yourself yourselves himself herself
itself ourselves themselves who whoever whom whomever whose what whatever which
whichever where wherever when whenever why how am is are was were be been being do
does did have has had can could must may might will would shall should and or but
nor so if because although though as while than whether unless until since to of
in on at by for from with without about into through over under between among above
below upon against during per via not no some any all both each either neither
none such there here else also only just anyone anybody anything everyone everybody
everything someone somebody something nobody nothing
""".split())
PROPER_SPELLINGS = {"US", "May", "Will"}


def training_segmenter(module, profile):
    def segment(text, **kwargs):
        if kwargs["remove_stopwords"]:
            raise ValueError("generic stopword filtering must be disabled")
        for tokenizer in ("spacy-noun-chunks", "spacy"):
            terms = [t for t in module.segment_prompt(text, granularity="word",
                word_tokenizer=tokenizer, keep_section=False, remove_stopwords=False)
                if t.strip().casefold() not in STOPWORDS or t.strip() in PROPER_SPELLINGS]
            if profile == "function-words" or len(terms) >= 2:
                return terms
        return module.segment_prompt(text, granularity="word", word_tokenizer="spacy")
    return segment
