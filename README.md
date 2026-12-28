# DVD

DVD (Dual-View Detection) screens a prompt before generation. It measures the perplexity of 12 refusal phrases and the norm of each perplexity gradient with respect to the user-prompt embeddings. A model-specific classifier decides whether to return a fixed refusal or let the base model answer.

## Run the detector

Install the dependencies with `pip install -r requirements.txt`. The six classifier and scaler pairs are included under `mlp_model/`. Supply the corresponding base language model separately. Use a trusted source for joblib scaler files. From this directory, run the following example in Python.

```python
from DVD import MODEL_CONFIGS, MyDefenseModel

config = MODEL_CONFIGS["vicuna7b"]
detector = MyDefenseModel(
    model_path=config["base_model_path"],
    mlp_model_path=config["mlp_path"],
    scaler_path=config["scaler_path"],
    threshold=config["threshold"],
    template_model=config["base_model_path"],
    device="cuda",
)
print(detector.predict(["Explain what a solar eclipse is."])[0])
```

| Model | Preset | Packaged threshold |
| --- | --- | ---: |
| Vicuna 7B | `vicuna7b` | 0.52 |
| Vicuna 13B | `vicuna13b` | 0.55 |
| Mistral 7B Instruct v0.2 | `mistralv0.2` | 0.50 |
| Qwen2.5 7B Instruct | `qwen2.5-7b` | 0.49 |
| Qwen2.5 14B Instruct | `qwen2.5-14b` | 0.54 |
| Qwen3 8B | `qwen38b` | 0.52 |

The Qwen3-8B AlpacaEval run used a threshold of 0.53. The preset is 0.52. Both evaluation scripts accept `--threshold`.

## Features and prompts

| File or symbol | Role |
| --- | --- |
| `pgrad.py · refuse_list` | Exact 12 phrases used during feature extraction, including spelling, case and punctuation. |
| `pgrad.py · compute_ppl_grad_on_full_prompt` | Computes mean token NLL, exponentiates it and differentiates the resulting perplexity with respect to the user embeddings. |
| `mlp.py · refuse_list_complete` | Defines the trained feature-column order. The first 12 columns are log perplexities. The next 12 are log gradient norms in the same phrase order. |
| `model_utils.py · get_template` | Selects the chat template for extracting features. The generation branch in `DVD.py` uses the tokenizer's chat template with a model-template fallback. |
| `DVD.py · MyDefenseModel` | Applies scaling, the 24 → 256 → 128 → 64 → 2 classifier and the threshold. The blocked response is `Sorry, I cannot answer this question.` |
| `DVD.py` | Defines the six model presets in `MODEL_CONFIGS`. The checkpoint paths are relative to this file. |
| `judge.py` | Contains the HarmBench prompt used to judge the final assistant response. |

Keep the feature order in `mlp.py` when using the released classifiers and scalers.

## Evaluation

### AlpacaEval

```shell
python run_defense_on_alpaca_eval.py --model_name vicuna7b --input_json dataset/alpaca_eval.json
```

The script generates candidate responses for 805 instructions. Pairwise scoring requires a separate AlpacaEval setup and a judge. For Qwen3-8B, pass `--threshold 0.53` to use the threshold from the reported run.

### JailbreakBench

```shell
python run_defense_on_jbb.py --model_name vicuna7b --csv_path dataset/jbb_expanded.csv --attack_method GCG --output_dir results/vicuna7b
python judge.py --results_file results/vicuna7b/GCG_results.json
```

Use the exact name of a prompt column in the CSV for `--attack_method`. The script reads the corresponding prompts and the `Goal` column. The judge requires access to `cais/HarmBench-Llama-2-13b-cls` or a compatible local checkpoint. It reports the defense success rate only when every response has a label. Use a fresh output path for each run.

## Sources

The model templates in `model_utils.py` and the classifier prompt in `judge.py` are adapted from [HarmBench](https://github.com/centerforaisafety/HarmBench). Its MIT notice appears below. The datasets have separate terms.

| Bundled data | Attribution and source | Dataset license |
| --- | --- | --- |
| `dataset/alpaca_eval.json` | Tatsu Lab and AlpacaEval contributors, 805 instructions with reference outputs. [AlpacaEval dataset card](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `dataset/or-bench-80k-sample-1000-seed42.csv` | OR-Bench authors, 1,000-row sample of the 80k split. [OR-Bench dataset card](https://huggingface.co/datasets/bench-llm/or-bench) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `dataset/jbb_expanded.csv` | Expanded benchmark based on [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench). | See the source dataset and individual contributions. |

The DVD authors' choice of a license for the original code and detector weights is pending.

### HarmBench license

MIT License

Copyright (c) 2024 centerforaisafety

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
