import logging

from vcache.inference_engine import SiliconFlowInferenceEngine


def answers_have_same_meaning_static(answer_a, answer_b):
    """
    Compare two answers to determine if they have the same meaning using static string comparison.

    Args:
        answer_a: The first answer to compare.
        answer_b: The second answer to compare.

    Returns:
        True if the answers have the same meaning, False otherwise.
    """
    answer_a = (
        str(answer_a)
        .strip()
        .rstrip(".")
        .lower()
        .replace(".", "")
        .replace(",", "")
        .replace('"', "")
        .replace("'", "")
        .replace("[", "")
        .replace("]", "")
    )
    answer_b = (
        str(answer_b)
        .strip()
        .rstrip(".")
        .lower()
        .replace(".", "")
        .replace(",", "")
        .replace('"', "")
        .replace("'", "")
        .replace("[", "")
        .replace("]", "")
    )

    # 对于情感分类任务，提取关键词进行比较
    positive_keywords = ["positive", "yes", "good", "great", "excellent", "好", "是"]
    negative_keywords = ["negative", "no", "bad", "poor", "terrible", "坏", "否"]
    
    def extract_sentiment(text):
        """提取文本的情感倾向"""
        text_lower = text.lower()
        has_positive = any(kw in text_lower for kw in positive_keywords)
        has_negative = any(kw in text_lower for kw in negative_keywords)
        
        if has_positive and not has_negative:
            return "positive"
        elif has_negative and not has_positive:
            return "negative"
        else:
            return text  # 无法判断，返回原文
    
    sentiment_a = extract_sentiment(answer_a)
    sentiment_b = extract_sentiment(answer_b)
    
    # 如果都能提取出情感，比较情感
    if sentiment_a in ["positive", "negative"] and sentiment_b in ["positive", "negative"]:
        return sentiment_a == sentiment_b
    
    # 否则使用原来的字符串比较
    answers_have_same_len = len(answer_a.split()) == len(answer_b.split())
    if answers_have_same_len:
        return answer_a == answer_b
    else:
        return False


def answers_have_same_meaning_llm(answer_a, answer_b):
    """
    Compare two answers to determine if they have the same meaning using LLM-based comparison.

    Args:
        answer_a: The first answer to compare.
        answer_b: The second answer to compare.

    Returns:
        True if the answers have the same meaning, False otherwise.
    """
    inference_engine = SiliconFlowInferenceEngine(temperature=0.0)
    system_prompt: str = "You are a judge evaluating whether two answers are semantically equivalent. Respond with only 'YES' if they convey the same meaning, or 'NO' if they differ significantly."
    user_prompt: str = f"Answer 1: {answer_a}\n\nAnswer 2: {answer_b}\n\nAre these answers semantically equivalent?"

    try:
        response: str = (
            inference_engine.create(user_prompt, system_prompt).strip().upper()
        )
        return "YES" in response
    except Exception as e:
        logging.warning(f"Error in LLM comparison: {e}. Returning False.")
        return False
