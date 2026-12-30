import pytest

from evals.run import questions, score
from rag.answer import NOT_FOUND, BedrockModel, ask, find_problem
from rag.chunk import Passage, load, sections
from rag.retrieve import BedrockVectors, Retriever

PASSAGES = load()
RETRIEVER = Retriever(PASSAGES)
VACUUM = "How long are deleted data files kept before vacuum removes them?"


def passage(text):
    return Passage("p#h/0", "p", "h", "Title", text)


def test_a_hash_inside_code_is_not_a_heading():
    raw = "intro\n## Real\n```python\n## not a heading\n```\nafter"
    assert [path for path, _ in sections(raw)] == [[], ["Real"]]


def test_layout_tags_are_removed_and_code_is_kept():
    text = " ".join(p.text for p in PASSAGES)
    assert "<TabItem" not in text and "<Aside" not in text
    assert "OPTIMIZE delta_table_name" in text


def test_passage_ids_are_unique():
    assert len({p.id for p in PASSAGES}) == len(PASSAGES)


def test_every_expected_section_exists():
    ids = {p.id.rsplit("/", 1)[0] for p in PASSAGES}
    for q in questions("dev") + questions("test"):
        assert set(q["expected"]) <= ids, q["question"]


def test_search_finds_the_vacuum_section():
    assert "delta-utility" in {p.page for p in RETRIEVER.search(VACUUM)}


@pytest.mark.parametrize("text,problem", [
    ("Files are kept for 7 days [1].", ""),
    ("Files are kept for 7 days. [1]", ""),
    ("Run `vacuum` to remove files [1]. The limit is 7 days [1].", ""),
    ("Files are kept for 30 days [1].", "number 30"),
    ("Run `purge` to remove files [1].", "'purge'"),
    ("Files are kept for 7 days [4].", "was not given"),
    ("Files are kept for 7 days.", "no citations"),
    ("Files are kept. They last 7 days [1].", "a sentence has no citation"),
    ("Files last 7 days [1]. Trust me.", "last sentence"),
])
def test_citation_check(text, problem):
    found = find_problem(text, [passage("The vacuum command keeps files for 7 days.")])
    assert problem in found if problem else found == ""


def test_a_good_answer_is_shown():
    result = ask(VACUUM, RETRIEVER, lambda s, u: "The default is 7 days [1].")
    assert result.status == "answered"


def test_an_invented_number_is_not_shown():
    result = ask(VACUUM, RETRIEVER, lambda s, u: "The default is 9999 days [1].")
    assert result.status == "passages" and "9999" not in result.text


def test_the_model_can_say_the_docs_do_not_answer():
    assert ask(VACUUM, RETRIEVER, lambda s, u: NOT_FOUND).status == "refused"


def test_a_model_failure_still_returns_passages():
    def broken(system, user):
        raise TimeoutError("slow")
    result = ask(VACUUM, RETRIEVER, broken)
    assert result.status == "passages" and result.sources


def test_off_topic_questions_never_reach_the_model():
    def must_not_run(system, user):
        raise AssertionError
    assert ask("What is the capital of France?", RETRIEVER, must_not_run).status == "refused"


def test_bedrock_requests_match_the_aws_api():
    """Stubber checks request and reply shapes against the AWS definitions, with no network call."""
    boto3 = pytest.importorskip("boto3")
    from botocore.stub import ANY, Stubber
    client = boto3.client("bedrock-runtime", region_name="us-east-1",
                          aws_access_key_id="x", aws_secret_access_key="x")
    with Stubber(client) as stub:
        stub.add_response("converse", {
            "output": {"message": {"role": "assistant", "content": [{"text": "7 days [1]."}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 1}},
            {"modelId": "m", "system": ANY, "messages": ANY, "inferenceConfig": ANY})
        assert BedrockModel("m", client)("system", "user") == "7 days [1]."


def test_bedrock_vectors_rank_by_similarity():
    import io
    import json

    class Fake:
        def invoke_model(self, modelId, body):
            v = [1.0, 0.0] if "cat" in json.loads(body)["inputText"] else [0.0, 1.0]
            return {"body": io.BytesIO(json.dumps({"embedding": v}).encode())}
    assert list(BedrockVectors(["cat", "dog"], Fake()).scores("a cat")) == [1.0, 0.0]


def test_scores_do_not_drop():
    result = score("dev", RETRIEVER)
    assert result["bm25_top5"] >= 13
