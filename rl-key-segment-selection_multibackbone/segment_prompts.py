"""Split raw prompts into semantic candidate clauses for the key-segment selector."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from chinese_stopwords import KEY_SEGMENT_STOPWORDS
from english_stopwords import ENGLISH_KEY_SEGMENT_STOPWORDS


SECTION_RE = re.compile(r"(\[对话历史\]\s*[:：]?|\[当前问题\]\s*[:：]?)")
SPEAKER_RE = re.compile(r"^\s*(客户|客服|用户|助手|user|assistant)\s*[:：]\s*", re.I)
STRONG_RE = re.compile(r"(?<=[。！？!?；;])\s*|\n+")
WEAK_RE = re.compile(r"(?<=[，,、：:])\s*")
CONNECTOR_RE = re.compile(r"(?=(?:但是|不过|可是|然后|另外|而且|所以|因此|如果|假如|能不能|可不可以|请问|麻烦|现在|还是))")
PUNCT_ONLY_RE = re.compile(r"^[\s，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]{}<>《》…—~`·\\/|_-]+$")
PLACEHOLDER_RE = re.compile(r"\[[A-Za-z_][A-Za-z0-9_ -]*\]")
ENGLISH_TOKEN_RE = re.compile(
    r"\[[A-Za-z_][A-Za-z0-9_ -]*\]|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*"
)
DOMAIN_WORDS = (
    "流量包", "控制面板", "轻量主机", "轻量云", "云主机", "云服务器", "客户经理",
    "手机短信", "海外短信", "自动续费", "备案主体", "资源ID", "公网IP", "系统镜像",
    "子域名", "主域名", "根域名", "二级域名", "三级域名", "域名解析",
    "内部网关", "内部AI网关", "AI网关", "内部ai网关", "ai网关",
    # Prevent jieba from crossing the boundary in “换个别的地址” and
    # producing the unrelated word “个别”.
    "更换", "更换个", "换个", "别的",
)

TOKEN_NORMALIZATION = {
    # “更换个” is added as a boundary-protection lexeme, but the quantifier
    # should not become part of the semantic keyword.
    "更换个": "更换",
}

_SPACY_PIPELINES: dict[str, object] = {}


def _load_spacy_pipeline(model_name: str):
    """Load and cache a spaCy English pipeline with a dependency parser."""
    pipeline = _SPACY_PIPELINES.get(model_name)
    if pipeline is not None:
        return pipeline
    try:
        import spacy  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "spaCy phrase segmentation requires spaCy. Install it with: "
            "pip install spacy"
        ) from exc
    try:
        # Named entities are not used for base noun chunks. Disabling NER
        # reduces work for large prompt collections while retaining the
        # tagger and dependency parser required by ``Doc.noun_chunks``.
        pipeline = spacy.load(model_name, disable=["ner"])
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model {model_name!r} is not installed. Install it with: "
            f"python -m spacy download {model_name}"
        ) from exc
    if "parser" not in pipeline.pipe_names:
        raise RuntimeError(
            f"spaCy model {model_name!r} has no dependency parser; noun-phrase "
            "segmentation requires a parsed English pipeline."
        )
    _SPACY_PIPELINES[model_name] = pipeline
    return pipeline


def _spacy_doc_segments(
    doc, folded_stopwords: set[str] | None, *, noun_chunks_only: bool = False
) -> list[str]:
    """Convert one parsed spaCy Doc into selector candidates."""
    def lexical_text(token) -> str:
        value = token.text.strip()
        if not value or token.is_space or token.is_punct:
            return ""
        return value

    def is_stopword(candidate: str, tokens) -> bool:
        """Match the complete candidate, never a substring inside a phrase."""
        if folded_stopwords is None:
            return False
        if candidate.casefold() in folded_stopwords:
            return True
        lexical_tokens = [token for token in tokens if lexical_text(token)]
        if len(lexical_tokens) == 1:
            lemma = str(lexical_tokens[0].lemma_ or "").strip().casefold()
            return bool(lemma and lemma in folded_stopwords)

        # Remove a complete multi-token candidate only when every lexical
        # component is scaffolding. This removes candidates such as
        # "a JSON object" and "the six questions", but preserves phrases such
        # as "How many more marriages" because ``marriage`` is informative.
        def token_is_scaffolding(token) -> bool:
            surface = lexical_text(token).casefold()
            lemma = str(token.lemma_ or "").strip().casefold()
            return (
                surface in folded_stopwords
                or bool(lemma and lemma in folded_stopwords)
                or token.like_num
            )

        return bool(lexical_tokens) and all(
            token_is_scaffolding(token) for token in lexical_tokens
        )

    chunks = {chunk.start: chunk for chunk in doc.noun_chunks}
    result: list[str] = []
    index = 0
    while index < len(doc):
        chunk = chunks.get(index)
        if chunk is not None:
            words = [value for token in chunk if (value := lexical_text(token))]
            if words:
                candidate = " ".join(words)
                if not is_stopword(candidate, chunk):
                    result.append(candidate)
            index = chunk.end
            continue
        token = doc[index]
        value = lexical_text(token)
        if not noun_chunks_only and value and not is_stopword(value, [token]):
            result.append(value)
        index += 1
    return result


def _register_spacy_placeholders(pipeline, texts) -> None:
    """Register bracket placeholders before single or batched tokenization."""
    from spacy.symbols import ORTH  # type: ignore

    placeholders = {
        placeholder
        for text in texts
        for placeholder in PLACEHOLDER_RE.findall(text)
    }
    for placeholder in placeholders:
        pipeline.tokenizer.add_special_case(placeholder, [{ORTH: placeholder}])


def _spacy_phrase_split(
    text: str, stopwords: set[str] | None, model_name: str, *, noun_chunks_only: bool = False
) -> list[str]:
    """Return non-overlapping noun phrases plus uncovered lexical words.

    This is domain-independent: spaCy's dependency parser supplies base noun
    chunks. Function words are removed *inside* chunks before the remaining
    words are joined, so ``the billing address`` becomes ``billing address``.
    Tokens outside noun chunks remain individual selector candidates.
    """
    pipeline = _load_spacy_pipeline(model_name)
    _register_spacy_placeholders(pipeline, [text])
    doc = pipeline(text)
    folded_stopwords = (
        {word.casefold() for word in stopwords} if stopwords is not None else None
    )
    return _spacy_doc_segments(doc, folded_stopwords, noun_chunks_only=noun_chunks_only)


def _word_split(
    text: str,
    tokenizer: str,
    stopwords: set[str] | None = None,
    spacy_model: str = "en_core_web_sm",
) -> list[str]:
    """Split text into lexical words, preserving placeholders such as [TOKEN] and [IP]."""
    if tokenizer == "auto":
        latin = len(re.findall(r"[A-Za-z]", text))
        cjk = len(re.findall(r"[\u3400-\u9fff]", text))
        tokenizer = "english" if latin > cjk else "jieba"
    if tokenizer == "english":
        tokens = ENGLISH_TOKEN_RE.findall(text)
    elif tokenizer in {"spacy", "spacy-noun-chunks"}:
        return _spacy_phrase_split(
            text, stopwords, spacy_model, noun_chunks_only=tokenizer == "spacy-noun-chunks"
        )
    elif tokenizer == "jieba":
        try:
            import jieba  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Word segmentation requires jieba. Install it with: pip install jieba"
            ) from exc
        for placeholder in PLACEHOLDER_RE.findall(text):
            jieba.add_word(placeholder, freq=10_000_000)
        for word in DOMAIN_WORDS:
            jieba.add_word(word, freq=10_000_000)
        tokens = jieba.lcut(text, cut_all=False, HMM=True)
    else:
        raise ValueError(f"Unsupported word tokenizer: {tokenizer}")
    normalized = [TOKEN_NORMALIZATION.get(token.strip(), token.strip()) for token in tokens]
    folded_stopwords = {word.casefold() for word in stopwords} if stopwords is not None else None
    return [
        token
        for token in normalized
        if token
        and not PUNCT_ONLY_RE.fullmatch(token)
        and (folded_stopwords is None or token.casefold() not in folded_stopwords)
    ]


def _split_long(text: str, max_chars: int, weak: bool) -> list[str]:
    result: list[str] = []
    for strong_piece in STRONG_RE.split(text):
        strong_piece = strong_piece.strip()
        if not strong_piece:
            continue
        pieces = WEAK_RE.split(strong_piece) if weak and len(strong_piece) > max_chars else [strong_piece]
        for piece in pieces:
            piece = piece.strip()
            if len(piece) <= max_chars:
                result.append(piece)
                continue
            clauses = [x.strip() for x in CONNECTOR_RE.split(piece) if x.strip()]
            if len(clauses) == 1:
                clauses = [piece[i : i + max_chars] for i in range(0, len(piece), max_chars)]
            result.extend(clauses)
    return result


def _merge_short(pieces: list[str], min_chars: int, max_chars: int) -> list[str]:
    merged: list[str] = []
    for piece in pieces:
        if merged and len(piece) < min_chars and len(merged[-1]) + len(piece) <= max_chars:
            merged[-1] += piece
        else:
            merged.append(piece)
    if len(merged) > 1 and len(merged[0]) < min_chars and len(merged[0]) + len(merged[1]) <= max_chars:
        first = merged.pop(0)
        merged[0] = first + merged[0]
    return merged


def segment_prompt(
    prompt: str, *, min_chars: int = 4, max_chars: int = 60,
    use_weak_punctuation: bool = True, keep_speaker: bool = False,
    keep_section: bool = True, granularity: str = "word", word_tokenizer: str = "jieba",
    remove_stopwords: bool = False, extra_stopwords: set[str] | None = None,
    spacy_model: str = "en_core_web_sm",
) -> list[str]:
    text = str(prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    section = "prompt"
    units: list[tuple[str, str]] = []
    for part in SECTION_RE.split(text):
        part = part.strip()
        if not part:
            continue
        if part.startswith("[对话历史]"):
            section = "history"
            continue
        if part.startswith("[当前问题]"):
            section = "question"
            continue
        for line in part.splitlines():
            line = line.strip()
            if not line:
                continue
            match = SPEAKER_RE.match(line)
            speaker = match.group(1) if match else ""
            content = SPEAKER_RE.sub("", line).strip()
            tags = []
            if keep_section:
                tags.append({"history": "历史", "question": "当前问题", "prompt": "文本"}[section])
            if keep_speaker and speaker:
                tags.append(speaker)
            prefix = f"[{'-'.join(tags)}] " if tags else ""
            units.append((prefix, content))
    segments: list[str] = []
    for prefix, content in units:
        if granularity == "word":
            stopwords = None
            if remove_stopwords:
                stopwords = (
                    KEY_SEGMENT_STOPWORDS
                    | ENGLISH_KEY_SEGMENT_STOPWORDS
                    | (extra_stopwords or set())
                )
            pieces = _word_split(content, word_tokenizer, stopwords, spacy_model)
        else:
            pieces = _split_long(content, max_chars, use_weak_punctuation)
            pieces = _merge_short(pieces, min_chars, max_chars)
        segments.extend(prefix + piece for piece in pieces if piece)
    # Do not restore the unfiltered original sentence if it contains only
    # stopwords; such a row has no useful key-segment candidate.
    if remove_stopwords or (granularity == "word" and word_tokenizer == "spacy-noun-chunks"):
        return segments
    return segments or [text]


def split_value(value: str, args) -> str:
    return json.dumps(segment_prompt(
        value, min_chars=args.min_chars, max_chars=args.max_chars,
        use_weak_punctuation=not args.no_weak_punctuation,
        keep_speaker=args.keep_speaker, keep_section=not args.no_section_prefix,
        granularity=args.granularity, word_tokenizer=args.word_tokenizer,
        remove_stopwords=args.remove_stopwords, extra_stopwords=args.extra_stopwords,
        spacy_model=args.spacy_model,
    ), ensure_ascii=False)


def process_csv(args) -> None:
    with Path(args.input).open("r", encoding=args.encoding, newline="") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or args.text_column not in reader.fieldnames:
            raise ValueError(f"CSV does not contain {args.text_column!r}")
        fields = list(reader.fieldnames)
        if args.segments_column not in fields:
            fields.append(args.segments_column)
        with Path(args.output).open("w", encoding="utf-8-sig", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields)
            writer.writeheader()
            for row_index, row in enumerate(reader):
                if args.max_samples is not None and row_index >= args.max_samples:
                    break
                row[args.segments_column] = split_value(row.get(args.text_column, ""), args)
                writer.writerow(row)


def process_jsonl(args) -> None:
    with Path(args.input).open("r", encoding=args.encoding) as src, Path(args.output).open("w", encoding="utf-8") as dst:
        sample_count = 0
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            if args.max_samples is not None and sample_count >= args.max_samples:
                break
            obj = json.loads(line)
            if args.text_column not in obj:
                raise ValueError(f"Line {line_no} does not contain {args.text_column!r}")
            obj[args.segments_column] = json.loads(split_value(obj[args.text_column], args))
            dst.write(json.dumps(obj, ensure_ascii=False) + "\n")
            sample_count += 1


def process_parquet(args) -> None:
    """Segment one text column while preserving the other Parquet columns."""
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Parquet input requires pandas and a Parquet engine. Install them "
            "with: pip install pandas pyarrow"
        ) from exc
    try:
        frame = pd.read_parquet(args.input)
    except ImportError as exc:
        raise RuntimeError(
            "Reading Parquet requires pyarrow or fastparquet. Install one with: "
            "pip install pyarrow"
        ) from exc
    if args.text_column not in frame.columns:
        raise ValueError(f"Parquet does not contain {args.text_column!r}")
    if args.max_samples is not None:
        frame = frame.iloc[:args.max_samples].copy()
    else:
        frame = frame.copy()
    texts = frame[args.text_column].fillna("").astype(str).tolist()
    if (
        args.word_tokenizer == "spacy"
        and args.granularity == "word"
        and args.no_section_prefix
        and not args.keep_speaker
    ):
        pipeline = _load_spacy_pipeline(args.spacy_model)
        _register_spacy_placeholders(pipeline, texts)
        stopwords = None
        if args.remove_stopwords:
            stopwords = (
                KEY_SEGMENT_STOPWORDS
                | ENGLISH_KEY_SEGMENT_STOPWORDS
                | args.extra_stopwords
            )
        folded_stopwords = (
            {word.casefold() for word in stopwords}
            if stopwords is not None else None
        )
        docs = pipeline.pipe(
            texts,
            batch_size=args.spacy_batch_size,
            n_process=args.spacy_n_process,
        )
        try:
            from tqdm.auto import tqdm  # type: ignore
        except ImportError:
            print(
                "tqdm is not installed; continuing without a progress bar. "
                "Install it with: pip install tqdm"
            )
            parsed_docs = docs
        else:
            parsed_docs = tqdm(
                docs, total=len(texts), desc="spaCy segmentation", unit="prompt"
            )
        frame[args.segments_column] = [
            _spacy_doc_segments(doc, folded_stopwords) for doc in parsed_docs
        ]
    else:
        try:
            from tqdm.auto import tqdm  # type: ignore
        except ImportError:
            values = texts
        else:
            values = tqdm(texts, total=len(texts), desc="Segmentation", unit="prompt")
        frame[args.segments_column] = [
            json.loads(split_value(value, args)) for value in values
        ]
    try:
        frame.to_parquet(args.output, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Writing Parquet requires pyarrow or fastparquet. Install one with: "
            "pip install pyarrow"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Split prompts into lexical words or semantic clauses.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["csv", "jsonl", "parquet"], required=True)
    parser.add_argument("--text-column", default="prompt")
    parser.add_argument("--segments-column", default="segments")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--granularity", choices=["word", "clause"], default="word")
    parser.add_argument(
        "--word-tokenizer", choices=["jieba", "english", "spacy", "spacy-noun-chunks", "auto"], default="jieba"
    )
    parser.add_argument(
        "--spacy-model", default="en_core_web_sm",
        help="spaCy English pipeline used by --word-tokenizer spacy.",
    )
    parser.add_argument(
        "--spacy-batch-size", type=int, default=64,
        help="Number of texts submitted per spaCy nlp.pipe batch (default: 64).",
    )
    parser.add_argument(
        "--spacy-n-process", type=int, default=1,
        help="spaCy worker processes for Parquet batching (default: 1).",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Only process the first N data rows; default is to process all rows.",
    )
    parser.add_argument("--min-chars", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=60)
    parser.add_argument("--no-weak-punctuation", action="store_true")
    parser.add_argument("--keep-speaker", action="store_true")
    parser.add_argument("--no-section-prefix", action="store_true")
    parser.add_argument(
        "--remove-stopwords", action="store_true",
        help="Remove pronouns, tone particles, connectors, and polite filler words from word segments.",
    )
    parser.add_argument(
        "--stopwords-file",
        help="Optional UTF-8 text file containing one additional stopword per line.",
    )
    args = parser.parse_args()
    if args.min_chars < 1 or args.max_chars < args.min_chars:
        parser.error("Require 1 <= min-chars <= max-chars")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be >= 1")
    if args.spacy_batch_size < 1:
        parser.error("--spacy-batch-size must be >= 1")
    if args.spacy_n_process < 1:
        parser.error("--spacy-n-process must be >= 1")
    args.extra_stopwords = set()
    if args.stopwords_file:
        stopwords_path = Path(args.stopwords_file)
        if not stopwords_path.is_file():
            parser.error(f"--stopwords-file does not exist: {stopwords_path}")
        args.extra_stopwords = {
            line.strip()
            for line in stopwords_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.format == "csv":
        process_csv(args)
    elif args.format == "jsonl":
        process_jsonl(args)
    else:
        process_parquet(args)
    print(f"Segmented data saved to: {args.output}")


if __name__ == "__main__":
    main()
