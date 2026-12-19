# Compute options for the solo MEDIQA run

## Pilot recommendation

Request a single four-hour private GPU pilot for the next larger-model evaluation. Qwen2.5 3B Instruct Q4_K_M ranked all eight fabricated contrasts correctly. The shared two-vCPU Linux environment took 98.68 seconds for the 16 short inputs, then averaged 4.885 seconds per pair on six longer examples. That extrapolates to 6.41 hours for 4,725 similarly sized pairs. Sentence inference was also running, so the contention and the small synthetic sample limit this estimate. Neither the M2 Air nor a GPU was timed. This is evidence about throughput, not competition quality.

For the pilot, first establish that CPU and GPU label rankings agree on the eight fabricated checks with the same model weights and prompt. Then time 100 representative pairs in a private approved environment. Reuse the development protocol only after fixing one integration design and its success criteria before looking at new ratings. Do not re-score multiple prompt variants on these same 105 cases. If the private environment is unavailable, continue with the CPU judge or use public hardware only for synthetic timing.

## Current hardware

Continue using the 16 GB M2 Air for E5, sentence alignment, tabular models and scoring. Run only one large model at a time. Keep the active model on the internal SSD. The optional 3B GGUF file takes about 1.93 GB. The 64 GB drive is useful for a copy of the code and public weights. Keep private data and caches off unencrypted removable storage.

Request a short, private GPU allocation once a larger model passes the synthetic checks and would take more than four hours for a complete local pass, or if a planned model cannot fit in memory. This four-hour trigger is a project scheduling choice. For 4,725 reference pairs it corresponds to about 3.05 seconds per pair. Benchmark the target environment before committing compute to all cases. Do not assume the cloud CPU benchmark measures M2 performance.

A first request can be one 24 GB NVIDIA L4, A10 or RTX 4090 for four hours with 32 GB system RAM and 40 GB scratch space. Use a private, approved noncommercial environment for any real data. Start with a small timing run, estimate the completion cost, then stop if the method fails the quality check. This allocation is an estimate for inference. There is no demonstrated need for an A100 or multi-GPU training.

### Suggested message to your mentor when the trigger is met

> Could we reserve one 24 GB GPU for a four-hour MEDIQA research pilot? I want to benchmark a frozen bilingual judge against our CPU baseline. I’ll start with fabricated examples, check throughput and memory, and only process restricted competition data if the environment and intended use are approved.

## Public services checked against provider documentation

Prices and quotas can change. These are published limits, not confirmations of account eligibility. No account was created, no API was called with case text, and no paid resources were started.

| Option | Published offer | Use in this project |
|---|---|---|
| [Modal Starter](https://modal.com/pricing) | $30 monthly compute credits. Listed L4 price $0.000206/s and T4 price $0.000150/s. | A four-hour L4 run costs about $2.97 in GPU time before CPU, memory and other charges. Set a spending limit before use. Overages are billable. Model API tokens are billed separately from the first request. |
| [Google Colab](https://research.google.com/colaboratory/faq.html) | Free GPU access subject to availability. Free sessions run at most 12 hours, and may end sooner. | Try installation and fabricated timing examples. Avoid deadline dependencies. |
| [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) | Five GPU minutes per day for a free account. Queuing applies. | Useful for short Spaces demos. Too limited for a full evaluation. |
| [GroqCloud](https://console.groq.com/docs/rate-limits) | The free table listed GPT-OSS-20B at 10 requests/minute, 100/day, 8,000 tokens/minute and 200,000/day. | At one request per reference pair, 4,725 pairs take at least 48 quota days. Use only fabricated examples. [Data handling](https://console.groq.com/docs/your-data) includes retention exceptions. |
| [Gemini Developer API](https://ai.google.dev/gemini-api/docs/pricing) | Select models have free input and output quotas. | [Terms](https://ai.google.dev/gemini-api/terms) explicitly caution against submitting sensitive, confidential or personal data to unpaid services. Keep the competition material out. |
| [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/pricing) | The current table lists no bundled monthly inference credits for free users. | Do not budget for free hosted inference here. Downloading public weights for local use is separate. |

The competition permits closed weights in some categories. That distinction does not give permission to send restricted answers, images or references to providers. Check data-processing approval, noncommercial use and the specific model license before using an external machine for any competition files. The safest free experiment uses entirely fabricated text and public weights on a clean project copy. Do not sync the working directory.

## Larger local benchmark

The optional model uses the [Qwen research license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), restricted to noncommercial research and evaluation. The [quantized file](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF) is verified by SHA-256. We use it for a separate synthetic benchmark only. No outputs from this benchmark enter the fitted competition model.

After the README setup, use a clean code copy with no private files for the following experiment. The benchmark reuses a fixed system prompt, scores three next-token labels and does no text generation. It times six example pairs after warmup. Its full-run extrapolation assumes equal-length inputs and throughput, so budget separately for longer inputs. The small synthetic checks are for detecting obvious failures.

```sh
source .venv/bin/activate
python -m pip install llama-cpp-python==0.3.38
python fetch_3b.py
python benchmark.py models/qwen3b.gguf
```
