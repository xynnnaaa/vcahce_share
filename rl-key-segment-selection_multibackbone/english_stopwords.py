"""English function/filler words excluded from key-segment candidates.

This list intentionally follows the Chinese pipeline's aggressive filtering:
pronouns, determiners, auxiliaries, conjunctions, prepositions, particles,
quantifiers, question scaffolding, polite filler, and negation forms are all
removed.  Domain nouns and content/action verbs such as ``refund``, ``port``,
``change``, ``open`` and ``cancel`` remain selectable.

Entries are lowercase; callers must compare with :meth:`str.casefold`.
"""

ENGLISH_KEY_SEGMENT_STOPWORDS = {
    # Articles, determiners, demonstratives, and quantifiers.
    "a", "an", "the", "this", "that", "these", "those",
    "some", "any", "each", "every", "either", "neither", "both", "all",
    "another", "other", "others", "such", "same", "own",
    "few", "fewer", "fewest", "little", "less", "least",
    "many", "much", "more", "most", "enough", "several",
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "first", "second",
    "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "last", "next",

    # Personal, possessive, reflexive, relative, and indefinite pronouns.
    "i", "me", "my", "mine", "myself",
    "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "who", "whom", "whose", "which", "what", "whatever", "whoever",
    "anybody", "anyone", "anything", "everybody", "everyone", "everything",
    "nobody", "nothing", "somebody", "someone", "something",

    # Copulas, auxiliaries, and modal verbs.
    "am", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "doing", "done",
    "have", "has", "had", "having",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",

    # Negation, including contractions preserved as one token by the tokenizer.
    "no", "not", "never", "none", "nor", "neither", "without",
    "ain't", "aren't", "can't", "cannot", "couldn't", "didn't", "doesn't",
    "don't", "hadn't", "hasn't", "haven't", "isn't", "mightn't", "mustn't",
    "needn't", "shan't", "shouldn't", "wasn't", "weren't", "won't", "wouldn't",
    "n't", "'d", "'ll", "'m", "'re", "'s", "'ve",

    # Coordinators, subordinators, and discourse connectors.
    "and", "or", "but", "yet", "so", "because", "since", "although",
    "though", "even", "if", "unless", "whether", "while", "whereas",
    "therefore", "however", "moreover", "furthermore", "also", "otherwise",
    "then", "thus", "hence", "anyway", "besides",

    # Prepositions and particles.
    "about", "above", "across", "after", "against", "along", "among", "around",
    "at", "before", "behind", "below", "beneath", "beside", "between", "beyond",
    "by", "despite", "down", "during", "except", "for", "from", "in", "inside",
    "into", "near", "of", "off", "on", "onto", "out", "outside", "over",
    "past", "per", "through", "throughout", "to", "toward", "towards", "under",
    "underneath", "until", "up", "upon", "via", "with", "within",

    # Comparative/linking and generic adverbial function words.
    "as", "than", "too", "very", "quite", "rather", "really", "just", "only",
    "already", "still", "again", "ever", "always", "sometimes", "often",
    "usually", "now", "currently", "today", "here", "there", "where", "when",
    "why", "how", "perhaps", "maybe", "probably", "possibly",

    # Generic request scaffolding, greetings, politeness, and filler.
    "please", "kindly", "hello", "hi", "hey", "thanks", "thank", "sorry",
    "okay", "ok", "yes", "yeah", "yep", "well", "oh", "um", "uh",
    "help", "tell", "show", "explain", "want", "need", "like",

    # Dataset-independent task/format scaffolding. These describe how an
    # answer should be produced rather than the semantic content being cached.
    # Lemma-aware spaCy filtering also removes inflected forms (e.g.
    # answers/answered/answering from ``answer``).
    "answer", "question", "query", "read", "write", "return", "output", "provide",
    "give", "json", "object", "key", "text", "context", "passage",
    "narrative", "response", "commentary", "follow", "following", "list", "order", "contain",
    "exactly", "verbatim", "additional", "instruction", "format",
    "schema", "markdown", "xml", "unknown", "indeterminate", "ambiguous",

    # Semantically light verbs that occur broadly across unrelated prompts.
    # Do not add discriminative event verbs such as score, intercept, kick,
    # win, lose, increase, or decrease here.
    "get", "look", "make", "take", "use", "find",

    # Generic task-operation verbs. The object/event candidates carry the
    # cache identity; these instructions are shared across many ID_Sets.
    "identify", "determine", "calculate", "compute", "consider", "describe",
    "analyze", "examine", "interpret",

    # Additional light motion/state verbs. Lemma-aware filtering maps
    # goes/going/went/gone to ``go`` when they are standalone candidates.
    "go",

    # Standalone manner/discourse adverbs common in generated instructions or
    # narrative glue. Exact candidate matching means meaningful compounds are
    # retained (for example, ``after-tax income`` is not equal to ``after``).
    "carefully", "strictly", "precisely", "fully", "exclusively",
    "respectively", "syntactically", "finally", "eventually", "actually",
    "meanwhile", "subsequently", "immediately", "thoroughly", "meticulously",
    "solely",

    # Generic generated-task scaffolding and low-information descriptors.
    "single", "array", "explanatory", "information", "value", "number", "numbered",
    "task", "job", "role", "analyst", "instruction", "guideline", "template",
    "property", "mapping", "sequence", "example", "formatting", "prose",
    "wording", "require", "required", "supply", "deliver", "produce",
    "ensure", "adhere", "observe", "perform", "extract", "parse",
    "appropriate", "concise", "valid", "plain", "named", "match",

    # Complete spaCy noun-phrase candidates seen in generated QA templates.
    # Matching remains exact: adding "a json object" does not remove a longer
    # candidate that merely contains those words alongside domain content.
    "a json object", "the json object", "a single json object",
    "only a json object", "the passage", "a passage", "the narrative",
    "the historical narrative", "the questions", "the answer",
    "a definitive answer", "only the information", "the information",
    "the supplied information", "supplied information",

    # Output instructions and escaped answer templates observed in the QA data.
    "no comments", "no other content", "no other characters",
    "no extra output", "no extraneous output", "no extraneous keys",
    "any extraneous keys", "extraneous keys",
    "any prose or extraneous information",
    "any narrative commentary or extraneous characters",
    "json syntax", "strict json", "the json structure", "solely the json object",
    "a clean json object", "a json document",
    "a single line whitespace‑minimal json string",
    "a single line whitespace-minimal json string",
    r"the required json object.\n- step",
    "each answer string", "the answer strings", "the eight numeric answers",
    "its respective question", "the corresponding question",
    "the corresponding numbered question",
    "an array of strings", "no prose or explanation",
    "no additional characters", "any whitespace",
    # Complete standalone candidates from placeholders and split currency values.
    "<", ">", "£",
    "no extra keys", "any extra keys",
    "the answer string", "its answer string", "answer strings",
    "the corresponding answer string", "the corresponding answer strings",
    "the exact answer string", "the appropriate answer string",
    "the exact output format", "code fences",
    "a strict json object", "only a strict json object",
    "a single strict json object", "a pure json object",
    "a single line json object", "a perfectly valid json object",
    "a compact json object", "a well‑formed json object",
    "a well-formed json object", "a single well‑formed json object",
    "a single well-formed json object", "a strict json array",
    "a single json document", "a valid json document", "a strict json document",
    "a json dictionary", "a json payload", "a json string",
    "a json structure", "only the json structure", "this json structure",
    "the required json structure", "a strict json structure",
    "the strict json structure", "the specified json structure",
    "strict json format", "a strict json format", "the strict json format",
    "a precise json format", "the specified json format", "the exact json format",
    "json form", "pure json", "the final json", "syntactically correct json",
    "the json syntax", "proper json syntax", "the strict json specification",
    r'\",\"question2\":\"',
    r'\"q1\":\"<answer>\",\"q2\":\"<answer>\",\"q3\":\"<answer>\",'
    r'\"q4\":\"<answer>\",\"q5\":\"<answer>' "\\",
}

# Generated JSON/question templates frequently expose these as standalone
# candidates. Construct them mechanically to cover datasets with many fields.
ENGLISH_KEY_SEGMENT_STOPWORDS.update(
    {f"q{index}" for index in range(1, 101)}
    | {f"answer{index}" for index in range(1, 101)}
    | {f"question{index}" for index in range(1, 101)}
    | {f'\\"answer{index}\\' for index in range(1, 101)}
)
