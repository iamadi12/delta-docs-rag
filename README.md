# Delta Docs RAG

Ask a question about Delta Lake and get an answer from its documentation, with a source for every
sentence. An answer that cites nothing, or that contains a number, setting or command its source
does not contain, is not shown.

```mermaid
flowchart LR
  D[18 docs pages] --> C[324 passages, one or more per heading]
  Q[Question] --> S[Search: top 5 passages] --> G{Enough of the question's words found?}
  C --> S
  G -- no --> R[Refuse]
  G -- yes --> M[Model on Amazon Bedrock] --> K{Citations check out?}
  K -- yes --> A[Answer with sources]
  K -- no --> P[Show the passages instead]
```

## Run it

Open the repository in GitHub Codespaces, or use Python 3.11+:

```bash
pip install -r requirements-dev.txt
python -m rag "How long does vacuum keep old files?"
pytest -q                  # 22 tests
python -m evals.run        # scores on the test questions
python -m evals.run --mlflow   # also records the run in MLflow
```

Without a model it returns the closest passages. To get written answers, set up AWS credentials and
name a Bedrock model you have access to:

```bash
export AWS_REGION=... BEDROCK_MODEL=...
export VECTORS=bedrock SEARCH_MODE=hybrid   # optional: Titan embeddings, one paid call per passage
```

## How good is the search?

`evals/questions.json` holds 54 questions. I used 22 of them ("dev") to choose the settings and kept
32 ("test") for the scores below. 24 of the test questions have an answer in the docs and 8 do not.

| Search | Right section first | Right section in top 5 |
|---|---|---|
| Keywords (BM25), the default | 10 of 24 | 17 of 24 |
| Offline vectors (LSA) | 7 of 24 | 17 of 24 |
| Both combined | 11 of 24 | 18 of 24 |

- Keywords are the default because they put the right section first more often on the dev questions
  (9 of 16, against 5 for both combined). One question's difference on the test set is too small to
  change that.
- Most misses are questions that share few words with the docs. "Does Delta lock the table while
  writing?" should find "Optimistic concurrency control". Pretrained embeddings are meant for this gap,
  so the Titan option is the next thing to measure.
- The word check refuses 4 of the 8 questions the docs cannot answer and none of the 24 they can.
  The other 4 reach the model, which is told to say so when the passages do not help.

These scores cover search and refusals. **Written answers have not been scored with a real Bedrock
model yet.** The tests check the Bedrock calls against the AWS API definitions with fake replies.

## Choices

| Choice | Reason |
|---|---|
| Split by heading, never inside a code block | A heading says what a passage is about, and half a command is useless |
| Heading words count three times | It lifts the section about a topic above pages that only mention it |
| Search rankings are combined by position | Keyword and vector scores are on different scales |
| The check on citations is plain code | It is fast, free and gives the same result every time |
| Passages are treated as reference text | The model is told to ignore any instructions inside them |

## Known limits

- The citation check catches invented numbers, settings and commands. It cannot tell when a sentence
  misreads its source.
- I wrote the questions and their expected sections, so the scores mainly show whether a change helps.
- Only 18 pages are loaded, copied at one commit. See `corpus/README.md` for the source and license.
