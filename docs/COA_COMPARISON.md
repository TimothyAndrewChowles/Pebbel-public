# GPT-OSS 20B and a frontier API for T12 account mapping

The public experiment estimates the cost of two ways to map T12 line descriptions to a standardized chart of accounts. One path uses GPT-6.2 Sol through the OpenAI API. The other runs an adapted GPT-OSS 20B checkpoint on rented GPU infrastructure. The rates come from providers. The workload, staffing hours, throughput, and review sensitivity are planning assumptions. The dataset is synthetic and neither model has been scored on it.

## First-year cost scenario

At 50,000 labels per month, the API has the lowest modeled first-year cost at equal accuracy. Serverless hosting has a lower infrastructure bill than the API in this scenario. The engineering time required to tune, deploy, and maintain the model outweighs that savings.

| 50,000 labels per month | Frontier API | GPT-OSS 20B, serverless | GPT-OSS 20B, dedicated |
| --- | ---: | ---: | ---: |
| Tokens or hosting and storage per month | $54.00 | $10.21 | $200.60 |
| One-time engineering plus training compute | $450.00 | $2,259.44 | $2,259.44 |
| Ongoing engineering per month | $75.00 | $225.00 | $225.00 |
| **First-year total** | **$1,998.00** | **$5,081.94** | **$7,366.64** |
| **First-year average per month** | **$166.50** | **$423.50** | **$613.89** |

The API path assumes 6 setup hours and 1 maintenance hour per month. The GPT-OSS path assumes 30 setup hours covering adapter development, evaluation, packaging, and deployment, plus 3 maintenance hours per month. Both paths value engineering time at $75 an hour. The additional setup time alone is worth $1,800. Modeled training compute adds $9.44 for 16 hours on a Runpod A40.

The API estimate assumes 240 uncached input tokens and 60 billed output tokens per label, including any reasoning tokens. The hosting estimate uses one RTX A5000 for 730 hours per month or serverless 24 GB capacity billed for active processing plus two hours of overhead per month. Both hosted options include 50 GB of network storage. Throughput is assumed at two labels per active GPU second. The model excludes common data preparation and routine review, taxes, and API prompt caching or batch discounts.

At equal accuracy and with the other assumptions held fixed, serverless hosting crosses the API at about **313,000 labels per month**. Dedicated hosting crosses at about **464,000**. Use actual billed tokens and measured GPU time before relying on those thresholds.

## How accuracy changes the decision

The base comparison gives both paths the same accuracy. If an incorrect mapping adds $0.25 in correction work, each percentage point of accuracy is worth $125 per month at 50,000 labels. A 5-point API advantage would widen its lead over serverless to about $882 per month. A 3-point advantage for the tuned model would instead make serverless about $118 per month cheaper. These are sensitivities, not model scores.

## Synthetic benchmark

The CSV contains 144 invented multifamily accounts across six categories. It includes abbreviated descriptions, payroll-versus-contractor labor, utilities-versus-repairs, and similar wording on tax and insurance charges. The context column records the short accounting memo used to set the answer key. The split is by fictional property.

| Split | Properties | Labels | Examples per category |
| --- | ---: | ---: | ---: |
| Train | 6 | 72 | 12 |
| Validation | 2 | 24 | 4 |
| Test | 4 | 48 | 8 |

Train the adapter on the train split and select settings on validation. Compare base GPT-OSS 20B, adapted GPT-OSS 20B, and GPT-6.2 Sol with the same category definitions and the same account description and context on the frozen test split. Keep the answer key out of model requests. Record the checkpoint, settings, response latency, token usage, engineering hours, and billed GPU time. Use exact-match accuracy, macro F1, and the invalid output rate. The public, balanced test set is a demonstration dataset. A production decision needs a larger blind sample with the mix of categories and ambiguous cases expected in use.

The scorer expects a CSV per model with `example_id` and `predicted_label` columns, plus optional `latency_ms`. Include a row for every test case. Leave `predicted_label` blank for a failed or skipped request. The scorer matches examples by ID and counts labels outside the allowed set as invalid.

```bash
python src/compare_coa_costs.py
python src/score_coa_benchmark.py base.csv adapted.csv frontier.csv
```

The cost simulator and scorer run locally with Python 3.10+ and no extra packages. Live frontier inference requires an OpenAI API account and API key. A hosted GPT-OSS run requires an appropriate GPU runtime and a GPU provider account. The public comparison uses only the fictional data linked below.

- [Synthetic benchmark dataset](../data/synthetic_coa_benchmark.csv)
- [Editable cost assumptions](../config/coa_cost_assumptions.json)
- [Calculated cost scenarios by monthly volume](coa_cost_scenarios.csv)
- [OpenAI GPT-6.2 Sol pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol) and [GPT-OSS 20B model](https://developers.openai.com/api/docs/models/gpt-oss-20b)
- [Runpod GPU and network storage rates](https://www.runpod.io/articles/guides/ai-server-cost)
