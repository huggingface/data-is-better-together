# Multilingual Prompt Evaluation Project (MPEP)

*🏅 There were not enough language-specific benchmarks for open LLMs. We wanted to create a leaderboard for more languages by leveraging the community!🏅*

## What is it?

The Multilingual Prompt Evaluation Project (MPEP) is a community-driven effort to evaluate the performance of open language models across different languages. We translated a curated set of 500 high-quality prompts into multiple languages with the aim of evaluating the performance of models in different languages using [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval), an automated tool for evaluating instruction/chat models based on LLM evaluation.

## How did we make it possible?

As the community created a dataset of 10k prompts [data-is-better-together/10k_prompts_ranked](https://huggingface.co/datasets/data-is-better-together/10k_prompts_ranked) with quality ratings as part of the Data is Better Together initiative. From this dataset, we curated a subset of 500 high-quality prompts that cover a diverse range of capabilities for a model, such as math, coding, relationships, email generation, etc.

However, these prompts were originally in English, so we asked the community to help us translate this curated dataset into different languages so that we could use the translated prompts to evaluate the performance of models for the languages we translate into.

## How did people contribute?

There were two ways to contribute to this effort: by becoming a language lead or as community contributor.

* The language leads were responsible for setting up a Hub organization and creating an Argilla Space for their language. They also gathered a community of people to help them translate the prompts and created a dashboard to track the progress of the translation effort with the guidance of Daniel van Strien. We need to thank them for their hard work!

* People who spoke the languages that were being translated into could contribute to the translation of prompts. They just needed a Hugging Face account to log in to the relevant Space and start translating the prompts.

## Which tools were used?

For the MPEP project, we used two main tools to help us manage the translation process.

- [Argilla](https://github.com/argilla-io/argilla): an open-source data annotation tool that we used for the translation of prompts. Argilla has the option of using Hugging Face for authentication, which makes it easier for the community to contribute to the translation of prompts.
- [Hugging Face Spaces](https://huggingface.co/spaces): a platform for hosting machine learning applications and demos. We'll use Spaces to host the Argilla tool for the translation of prompts.

To make easier the translation set up for users, we also created a series of notebooks that served as guidance.

## What did we achieve?

We started efforts to translate the prompts into several languages (shown below). Some of them successfully completed. The successful ones were Dutch and Russian, and almost finished with Spanish. Many groups began to work on translating the prompts into other languages. You can look at the resulting datasets [here](https://huggingface.co/datasets?search=MPEP_).

<table>
    <tr>
        <td>Arabic</td>
        <td>Cantonese</td>
        <td>Czech</td>
        <td>Dutch</td>
        <td>Filipino</td>
    </tr>
    <tr>
        <td>French</td>
        <td>German</td>
        <td>Hungarian</td>
        <td>Malagasy</td>
        <td>Portuguese</td>
    </tr>
    <tr>
        <td>Russian</td>
        <td>Slovak</td>
        <td>Spanish</td>
        <td>Swahili</td>
        <td>Tagalog</td>
    </tr>
    <tr>
        <td>Tamil</td>
        <td>Telugu</td>
        <td>Turkish</td>
        <td>Vietnamese</td>
    </tr>
</table>

## Compare LLM judgments with human judgments

For the next evaluation stage discussed in [#61](https://github.com/huggingface/data-is-better-together/issues/61), the offline helper `pairwise_agreement.py` compares independently collected human and model-judge preferences without calling an endpoint or uploading annotations.

Input is UTF-8 JSON Lines, one comparison per language, prompt ID and unordered model pair. Each row has fields `language`, `prompt_id`, `model_a`, `model_b`, `human_preference`, and `judge_preference`. Preferences are `a`, `b`, or `tie`, relative to the display order on each row. Collect the human preference separately from the model judge's response; do not use model-generated labels as human annotations. The following row is a **synthetic format example**, not a collected judgment:

```json
{"language":"bn","prompt_id":"example-1","model_a":"model-x","model_b":"model-y","human_preference":"a","judge_preference":"b"}
```

```bash
python community-efforts/prompt_translation/pairwise_agreement.py judgments.jsonl
```

The report separates language and model pair, counts exact agreement (including ties), provides Cohen's kappa and a confusion matrix, and reports agreement excluding comparisons with either tie. Undefined statistics are JSON `null`, not zero. Reversed display orders are normalized and duplicate comparisons are rejected. This tool expects one adjudicated human label and one judge label per comparison; it does not aggregate multiple raters or prove that a judge is reliable. Keep provenance and sample counts with the report, and confirm the source data license before sharing.

Run the synthetic-only tests from the repository root:

```bash
python -m unittest discover -s community-efforts/prompt_translation -p 'test_pairwise_agreement.py'
```
