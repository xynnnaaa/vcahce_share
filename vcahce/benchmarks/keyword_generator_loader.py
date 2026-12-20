"""Load the optional generator without changing the existing selector loader."""

import importlib.util
import os
import sys
from pathlib import Path


def load_keyword_generator(device, args):
    configured = os.environ.get("KEY_SELECTOR_SOURCE_DIR")
    default = Path(__file__).resolve().parents[2] / "rl-key-segment-selection_multibackbone"
    candidates = [Path(configured).expanduser(), default] if configured else [default]
    source = next((p for p in candidates if (p / "keyword_generator.py").is_file()), None)
    if source is None:
        raise FileNotFoundError("Generator source not found; set KEY_SELECTOR_SOURCE_DIR")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from keyword_generator import KeywordGenerator

    injector = None
    if args.key_generator_checkpoint:
        module_name = "ucloud_generator_lora_source"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, source / "model.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        injector = module.inject_lora
    return KeywordGenerator(
        args.key_generator_model, device, min_k=args.key_selector_min_k,
        max_k=args.key_selector_max_k, require_question=args.selector_require_question_keyword,
        remove_stopwords=args.selector_remove_stopwords, checkpoint=args.key_generator_checkpoint,
        max_input_tokens=args.key_generator_max_input_tokens,
        max_new_tokens=args.key_generator_max_new_tokens, lora_injector=injector,
    )
