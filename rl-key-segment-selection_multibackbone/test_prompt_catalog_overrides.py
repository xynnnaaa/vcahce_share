import json

from data import SegmentPair, apply_prompt_catalog_id_overrides, load_prompt_catalog


def test_prompt_catalog_overrides_both_pair_sides(tmp_path):
    rows = [
        SegmentPair(
            ["a"], ["b"], 0.0,
            {
                "pair_index_a": "10", "pair_index_b": "20",
                "id_a": "1", "id_b": "2",
            },
        )
    ]
    catalog = tmp_path / "review.jsonl"
    catalog.write_text(
        json.dumps({"pair_index": "10", "id_set": "7"}) + "\n"
        + json.dumps({"pair_index": "20", "id_set": "8"}) + "\n",
        encoding="utf-8",
    )

    stats = apply_prompt_catalog_id_overrides(rows, catalog)

    assert rows[0].metadata["id_a"] == "7"
    assert rows[0].metadata["id_b"] == "8"
    assert stats == {
        "catalog_rows": 2,
        "matched_pair_indices": 2,
        "changed_id_fields": 2,
        "supplemental_pair_indices": 0,
    }


def test_prompt_catalog_filters_stopwords_and_remaps_question_indices(tmp_path):
    catalog = tmp_path / "review.jsonl"
    catalog.write_text(
        json.dumps(
            {
                "prompt_key": "pair_index:10",
                "pair_index": "10",
                "id_set": "7",
                "segments": ["请问", "服务器", "服务器", "怎么", "退款"],
                "llm_question_keyword_indices": [1, 2, 4],
                "llm_question_keywords": ["服务器", "退款"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    samples = load_prompt_catalog(catalog, stopwords={"请问", "怎么"})

    assert len(samples) == 1
    assert samples[0].segments == ["服务器", "服务器", "退款"]
    assert samples[0].question_keyword_indices == [0, 1, 2]
