# TITHE for any text model

> **Status, 14 December 2026: research paused.** TITHE beat same-size GGUF and EXL3 files on a 1.5B model, but on a 7B that a 4 GB card cannot fine-tune it did not: a coding tie at 2.8 GB, and clearly worse at 2.2 GB. All results below, wins and losses, are reported as measured. Verdict files and the rules written before each round are in `results\verdicts`.

Cuts the cost of running AI models: turns a Hugging Face text model folder into one small `.tithe` file and runs it on the graphics card, with much less graphics memory than the model itself needs.

Since 11 December 2026 the work is on **dense** models (ordinary ones, without experts), and the aim is better quality than a GGUF file of the same size.

1. **Strip** what the profile never uses: images, sound, words of other languages.
2. **Compress** to the quality floor, usually 4.5 to 5.5 times smaller. Ten times only for models with much to strip, like Gemma 4 E2B (done with an earlier Gemma-only version of TITHE, not published here).

Mixture-of-experts models work too, including experts that wait in RAM, but that part is not developed further.

It uses the codec of that earlier Gemma 4 version, copied into `tany\codec`.

## Install

Windows, Python 3.14 (the version it was built and tested with), an NVIDIA RTX 30-series card or newer (the engine's kernels need compute capability 8.0+; tested on an RTX 3050 with 4 GB).

```powershell
pip install -r requirements.txt
```

Install PyTorch with CUDA from pytorch.org first. The tests need public datasets (WikiText-2, OASST1, Pile-10k, ARC, MMLU, HellaSwag, GSM8K, HumanEval), about 90 MB:

```powershell
python tools\get_data.py
```

It downloads them from Hugging Face at fixed revisions into `data\`. Comparisons against GGUF need a llama.cpp build; against EXL3, ExLlamaV3.

## Quick start

Can this model be compressed?

```powershell
.\tithe-any.bat look "C:\path\to\model folder"
```

Compress it:

```powershell
.\tithe-any.bat compress "C:\path\to\model folder"
```

Talk to it in the browser:

```powershell
.\tithe-any.bat page "out\NAME.tithe"
```

Or in this window:

```powershell
.\tithe-any.bat chat "out\NAME.tithe"
```

You can also drop a `.tithe` file onto `tithe-any.bat` to open the page, or a model folder to check it. The page and everything you write stay on this computer.

`compress` first lets the model write sample answers and collects statistics. Then it shows which words will be dropped and how large the loss will be, and asks before it goes on. The original files are never changed. If you stop it, run the same command again and it continues. Keep the laptop plugged in: a 1.5B model takes about 1½ hours.

## Fast and small mode

| | `--fast` | `--small` |
|---|---|---|
| Weights on the card | unpacked when loading, about 3.7 bits each | stay compressed as in the file, about 2.9 bits each |
| Writing, Qwen2.5-Coder 1.5B | 129 tokens/s | 28 tokens/s |
| Graphics memory | 831 MB | 685 MB |
| Loading | 4.4 s | 1.7 s |

Without either option, `chat` and `page` take fast mode if it fits the card, and small mode if not. The page has a switch for it.

Both modes run in TITHE's own engine, without PyTorch. It knows Llama, Qwen2, Qwen2.5, Qwen3, Mistral, Phi-3, Gemma 2, Gemma 3, OLMo 2, OLMoE and Qwen3-MoE, and needs a graphics card of the RTX 30 series or newer. All other models still run in PyTorch, which is slower: this one wrote 15 tokens/s there.

The engine picks the same next word as the PyTorch version at 99.1 to 99.5% of the places in the test texts, depending on the mode. Two PyTorch versions, one calculating with 16-bit and one with 32-bit numbers, differ from each other just as often.

Long conversations: the conversation memory takes 19 KB per token with this model. After a question of 9,800 tokens, fast mode still writes 108 tokens/s and needs 1,113 MB of graphics memory in all.

## Options of `compress`

| Option | Meaning |
|---|---|
| `--times 5.5` | How many times smaller than the 16-bit original the file should be. `auto` picks the smallest size whose expected loss is at most 0.035 (`Job.auto` in `tany\steps.py`): 5.5 for Qwen 1.5B, 4.5 for OLMoE. It ignores this computer's graphics card, because the file may be meant for another one |
| `--profile english-code` | What the model is for. Presets are the `.json` files in `profiles\`; copy one and edit it to make your own |
| `--code C:\my\project` | Also fit the model to your own source files. Every word piece they use stays |
| `--protect words.txt` | Words that must stay, on top of `profiles\protect.txt` |
| `--all-words` | Do not drop any words |
| `--tune 20` | Minutes of fine adjustment at the end, 0 for none |
| `--remove-experts 25` | Mixture-of-experts models: leave out this percentage of the experts in every layer, the least useful first. Costs a lot of quality, see the OLMoE result below |
| `--yes` | Do not ask |

For mixture-of-experts files, `chat` and `page` take `--expert-memory 1024`: so many MB of graphics memory for the experts, the least used ones stay in main memory. Without it, this happens by itself when the file does not fit the card.

`preview` does the same up to the question. If you change the protect list and run it again, it only takes seconds.

`test "model folder" "out\NAME.tithe"` gives the original and the compressed file the same tests and writes a page with the results and sample answers to `out\`. GGUF files of Qwen models can be added to the comparison.

`chat` also opens the original model folder, so you can compare answers yourself.

## First result: Qwen2.5-Coder 1.5B

Tested on 8 and 9 December 2026 on an RTX 3050 laptop. The GGUF files are ready-made ones for llama.cpp (bartowski). Speed and memory were measured on 9 December, plugged in, all in the same run; speeds vary by a few percent between runs (on 8 December the original wrote 21 tokens/s).

| | Original | TITHE 5.5x | GGUF IQ2_M | GGUF Q4_K_M |
|---|---|---|---|---|
| File size | 3087 MB | **563 MB** | 601 MB | 986 MB |
| Graphics memory while writing | 3093 MB | **831 MB**, small mode **685 MB** | 811 MB | 1179 MB |
| Writing speed, tokens/s | 19 | **129**, small mode 28 | 114 | 132 |
| Reading speed (a question of 1024 tokens), tokens/s | - | 1060, small mode 836 | 4329 | 5229 |
| Same next word as the original, coding | 100% | 96.6% | 89.1% | 97.0% |
| Same next word as the original, chat | 100% | 94.3% | 84.0% | 95.7% |
| Python problems solved (HumanEval) | 119 of 163 | 117 | 72 | 116 |
| C++ programs that compile | 33 of 50 | 36 | 17 | 31 |
| Java programs that compile | 40 of 50 | 37 | 22 | 46 |
| Small firmware tasks (16 tasks, 12 tries each) | 59 of 192 | 45 | 10 | 45 |
| School maths (GSM8K) | 124 of 192 | 109 | 81 | 117 |
| General knowledge (MMLU) | 621 of 1400 | 593 | 558 | 592 |

- TITHE is smaller than IQ2_M and better in every test, in most of them by a lot.
- In the tests TITHE is about as good as Q4_K_M, and its file is 43% smaller. Differences of a few answers are chance. Only in Java does Q4_K_M do significantly better (46 against 37), but the original itself has just 40.
- Maths and exact formulas suffer most. School maths fell from 65% to 57% right, which is a real loss (p = 0.003). In the firmware tasks, the quaternion formula came out right in 6 of 12 tries before and in none after.
- In fast mode TITHE writes about as fast as the GGUF files in llama.cpp, with a smaller file and less graphics memory than Q4_K_M.
- It reads questions 4 to 5 times more slowly than llama.cpp. You notice that when you paste long texts: one with 9,753 tokens took 15 seconds before the answer began. Follow-up questions only read what is new.

The same model in other sizes, without fine adjustment:

| | File | Distance from the original, chat | HumanEval | GSM8K |
|---|---|---|---|---|
| `--times 4.5` | 688 MB | 0.009 | 120 of 163 | 120 of 192 |
| `--times 7` | 443 MB | 0.076 | 104 | 105 |

These two were measured before the last corrections to the word list and to the maths test. Counted the same way, the original had 123 in GSM8K. So 4.5x lost almost nothing in these two tests and is still 30% smaller than Q4_K_M. In the firmware tasks it was no better than 5.5x. The 4.5x file was deleted on 10 December to make room on the disk; `compress --times 4.5` makes it again.

All results and sample answers: `results\Qwen2.5-Coder-1.5B-Instruct before and after.md`.

### Against GGUF files made with the same texts (12 December)

The files above are ready-made. A fairer rival is a GGUF that llama.cpp makes from the original with *our* profile texts as its guide (`llama-imatrix`, then `llama-quantize --imatrix`); anyone can make that for free. We made 13 of them, from 541 MB to 986 MB, some with a smaller word table, and tested the three that matter. The pass mark was written down before measuring (`CHECKLIST.md`, phase 5). The GGUF files wrote their answers in llama.cpp, from the same token numbers.

| | Original | TITHE 5.5x | GGUF IQ2_M, word table q4_K | GGUF IQ2_S | GGUF IQ4_XS |
|---|---|---|---|---|---|
| File size | 3087 MB | **563 MB** | 572 MB | 564 MB | 896 MB |
| Expected loss for the profile | 0 | **0.025** | 0.184 | 0.248 | 0.017 |
| Same next word as the original, coding | 100% | 96.6% | 89.3% | 87.7% | 96.8% |
| Python problems solved (HumanEval) | 119 of 163 | **117** | 75 | 66 | 117 |
| C++ programs that compile | 33 of 50 | **36** | 16 | 24 | 32 |
| Java programs that compile | 40 of 50 | 37 | 29 | 32 | 41 |
| School maths (GSM8K) | 124 of 192 | **109** | 81 | 75 | 112 |
| Four quizzes together (ARC-Easy, ARC-Challenge, MMLU, HellaSwag) | 1891 of 3600 | **1826** | 1667 | 1373 | 1948 |

Paired sign test, TITHE against the GGUF of about our size (IQ2_M with the smaller word table, the best of the near-size files):

| | TITHE right, GGUF wrong | GGUF right, TITHE wrong | p |
|---|---|---|---|
| Coding together (HumanEval, C++, Java, 263 tasks) | 79 | 9 | 4e-15 |
| All quizzes and writing tests (4055 items) | 737 | 480 | 2e-13 |
| Worst single test (Java) | 12 | 4 | 0.08 |

**Verdict: passed.** Every part of the pass mark is met: the loss is 0.14 times the GGUF's (needed: at most two thirds), no test is significantly worse, all tests together are significantly better, and coding is significantly better, as you required. Against IQ2_S, exactly our size, the result is the same.

What it does not show:

- **A GGUF needs about 870 MB, 1.55 times our size, to lose as little.** IQ4_XS (896 MB) loses a bit less than TITHE, ties in coding (190 against 190) and is significantly better in the quizzes (1948 against 1826, p = 2e-7).
- **At our size llama.cpp only has 2-bit formats, and they break down there.** The win is partly that cliff. The fair next rival is EXL3, which is made for sizes like this.
- **TITHE is not lossless.** Against the original it is significantly worse in school maths (p = 0.003) and in the quizzes together (p = 0.001); coding is a tie (190 against 192).

### Against EXL3 (12 and 13 December)

EXL3 (ExLlamaV3 1.7.2) is the strongest free rival at sizes like ours: it is built for 2 to 3 bits and spreads them along a trellis code. We converted our own copy of Qwen with EXL3's converter, guided by the same profile texts (319 rows of 2048 tokens), at eight settings from 569 to 588 MB. The rival was chosen by loss alone, before any other test: the lowest expected loss within 5% of our size (535 to 592 MB, your rule of 12 December). The pass mark was the same four parts as for GGUF, agreed before measuring. EXL3 files were read and wrote their answers through our own EXL3 reader in `tany\score.py`, from the same token numbers, greedy.

| EXL3 setting (bits: layers / output table / input table) | Size | Expected loss |
|---|---|---|
| **TITHE** | **563 MB** | **0.025** |
| 2.27 / 4 / 3 (the rival) | 588 MB | 0.119 |
| 2.20 / 4 / 3 | 577 MB | 0.135 |
| 2.16 / 4 / 3 | 570 MB | 0.142 |
| 1.98 / 4 / 4 | 570 MB | 0.193 |
| 1.98 / 5 / 3 | 570 MB | 0.198 |
| 1.80 / 5 / 4 | 569 MB | 0.265 |
| 1.80 / 6 / 3 | 569 MB | 0.269 |
| 1.63 / 6 / 4 | 571 MB | 0.371 |

| | Original | TITHE 5.5x | EXL3 2.27 bits |
|---|---|---|---|
| File size | 3087 MB | **563 MB** | 588 MB |
| Same next word as the original, coding | 100% | **96.6%** | 91.7% |
| Python problems solved (HumanEval) | 119 of 163 | **117** | 81 |
| C++ programs that compile | 33 of 50 | **36** | 28 |
| Java programs that compile | 40 of 50 | 37 | 37 |
| School maths (GSM8K) | 124 of 192 | **109** | 90 |
| Four quizzes together (ARC-Easy, ARC-Challenge, MMLU, HellaSwag) | 1891 of 3600 | **1826** | 1709 |

Paired sign test, TITHE against the EXL3 rival:

| | TITHE right, EXL3 wrong | EXL3 right, TITHE wrong | p |
|---|---|---|---|
| Coding together (HumanEval, C++, Java, 263 tasks) | 60 | 16 | 4e-7 |
| All quizzes and writing tests (4055 items) | 626 | 446 | 4e-8 |
| Significantly better alone | ARC-Easy (p 0.01), ARC-Challenge (0.007), GSM8K (0.005), HumanEval (2e-8) | | |
| Not significant | MMLU (0.09), C++ (0.08), HellaSwag (0.6), Java (37 against 37) | | |

**Verdict: passed.** The loss is 0.21 times EXL3's (needed: at most two thirds), no test is significantly worse, all tests together are significantly better, and coding is significantly better, against an EXL3 file 4% larger than ours.

What it does not show:

- **Cross-checked on 13 December** (`results\exl3\crosscheck.jsonl`) on text outside the profile: Python's own library source, 40 windows of 2048 tokens (81,880 scored), only windows whose word pieces TITHE still has (3 were skipped). EXL3 measured with ExLlamaV3's own tokenizer and forward pass, the way its perplexity script works, gives exactly the same result as through our reader (loss 1.29354 both ways), so the reader did not distort EXL3. Perplexity: original 3.012, **TITHE 3.143**, EXL3 3.646. Extra loss over the original: TITHE 0.043, EXL3 0.191, 4.5 times more. ExLlamaV3's ready-made script is in its source repository, not in the installed package, so its method was rebuilt rather than run.
- **EXL3 is faster and needs less graphics memory** (measured 13 December, `results\exl3\speed.jsonl`, twice each, the same prompt tokens, a 256-token answer timed from its first token, reading 1024 tokens at once):

  | | TITHE fast | TITHE small | EXL3 2.27 bits |
  |---|---|---|---|
  | Writing, tokens/s | 129 | 28 | **149** |
  | Reading, tokens/s | 1060 | 830 | **8100** |
  | Graphics memory while writing | 831 MB | **685 MB** | 715 MB |

  EXL3's cache was 2048 tokens, the least its generator accepts (TITHE starts with 1024 and grows); with 4096 it used 775 MB. So TITHE wins on quality per megabyte of file, not on speed: EXL3 writes about 15% faster in 115 MB less memory, and reads prompts about 8 times faster. TITHE's small mode is the only setting that uses less memory than EXL3, at a fifth of the speed.
- **One small model, one profile.** Qwen2.5-Coder 1.5B with the english-code profile; a larger model and other profiles are untested. EXL3 got 319 rows of profile text (its default is 250); more was not tried.
- **EXL3 does best with the cheapest word tables here.** Every bit moved from the layers to the word tables made it worse, so the gap is in how the layers are coded.

## Qwen2.5-Coder 7B: not better than GGUF (14 December)

The same tests and the same four-part pass mark as for the 1.5B, against GGUF files made with the same texts and within ±5% of our size. The 4 GB card is too small to tune a 7B, so these files are untuned, and the statistics used 299 of 595 texts.

| | TITHE 5.5x | GGUF IQ2_M | TITHE 7x | GGUF IQ2_XXS |
|---|---|---|---|---|
| Size | 2,797 MB | 2,780 MB | 2,204 MB | 2,273 MB |
| Expected loss | 0.0321 | 0.1001 | 0.2488 | 0.2401 |
| HumanEval (163) | 141 | 140 | 50 | 120 |
| C++ (50) | 39 | 43 | 32 | 42 |
| Java (50) | 48 | 47 | 24 | 45 |
| GSM8K (192) | 173 | 160 | 144 | 144 |
| ARC-Easy (600) | 557 | 564 | 494 | 542 |
| ARC-Challenge (1000) | 843 | 833 | 749 | 778 |
| MMLU (1400) | 844 | 827 | 716 | 782 |
| HellaSwag (600) | 454 | 442 | 398 | 416 |
| All tests together | 3,099 | 3,056 | 2,607 | 2,869 |
| **Verdict** | **not passed** | | **not passed** | |

- **2.8 GB:** TITHE met three of the four marks (loss 0.32 times the rival's, nothing significantly worse, all tests together better, p 0.031, maths better, p 0.007) but not coding: 228 against 230 of 263, p 0.86. Both files are near this model's coding ceiling.
- **2.2 GB:** a harder round with rules fixed before it ran. TITHE was significantly worse on six of eight tests, coding 106 against 207 (p 3e-21). Its loss was 20 times the forecast: without tuning, the errors of 28 layers pile up, and below about 2.5 bits per weight that becomes a cliff. GGUF's loss rose only 2.4 times over the same cut.
- Under those rules the 7B race is stopped. The 1.5B results stand; they did not carry over to an untuned 7B.

## Second result: OLMoE 1B-7B, a mixture-of-experts model

Tested on 10 and 11 December 2026 on the same laptop. OLMoE has 64 experts in each of its 16 layers and uses 8 of them per word. All three files use the same compression setting; the last two also leave out the experts that count least for the english-code profile.

| | Original | All experts | 25% removed | 50% removed |
|---|---|---|---|---|
| File size | 13839 MB | **3071 MB** | 2493 MB | 1809 MB |
| Graphics memory while writing | does not fit | 3217 MB | 3089 MB | 2277 MB |
| Writing speed, tokens/s | - | 34 (small mode) | 106 | 107 |
| Reading speed, tokens/s | - | 428 | 620 | 749 |
| With 1 GB for experts, the others in RAM: graphics memory | - | **1611 MB** | 1587 MB | 1567 MB |
| ... writing / reading speed, tokens/s | - | 29 / 318 | 29 / 355 | 40 / 577 |
| Expected loss for the profile, measured (limit 0.035) | 0 | **0.031** | 0.37 | 1.38 |
| Same next word as the original, coding | 100% | 94.3% | 81.3% | 59.9% |
| Same next word as the original, chat | 100% | 93.8% | 79.8% | 56.0% |
| Python problems solved (HumanEval) | not measured | 54 of 163 | 47 | 6 |
| C++ programs that compile | not measured | 18 of 50 | 10 | 0 |
| Java programs that compile | not measured | 20 of 50 | 15 | 0 |
| School maths (GSM8K) | not measured | 138 of 192 | 15 | 6 |
| Science, easy (ARC-Easy) | 486 of 600 | 490 | 361 | 178 |
| Science, hard (ARC-Challenge) | 615 of 1000 | 616 | 475 | 263 |
| General knowledge (MMLU) | 707 of 1400 | 695 | 535 | 397 |
| Common sense (HellaSwag) | 302 of 600 | 306 | 198 | 148 |

The original does not fit the card. It would take hours for each of the four writing tests, so they were left out, and whether compressing cost OLMoE anything in Python or maths is not known. The quizzes could be compared: the file with all experts is as good as the original, apart from chance.

### What removing experts costs for English + code

- **Neither 25% nor 50% stays within the quality limit.** 25% is ten times over it. That file still writes fluent text and tidy code, but gets single steps wrong: "$125 + $50 = $125". Its maths nearly disappears (maths is not part of the profile), and fewer of its programs compile. The Python difference, 47 against 54, may be chance.
- **50% is unusable.** The quizzes are close to guessing, no C++ or Java program compiles, and most of its Python, Java and C++ answers overrun the test's first length limit.
- **Even one expert of 64 is too many.** The compression alone uses 0.031 of the allowed 0.035, and the first removed expert per layer costs another 0.012.

| Removed per layer | 0 | 1 | 3 | 6 | 10 | 13 | 16 (25%) | 32 (50%) |
|---|---|---|---|---|---|---|---|---|
| Share of the expert work removed | 0 | 0.4% | 1.3% | 2.9% | 5.8% | 8.6% | 11.2% | 29.9% |
| Expected loss for the profile | 0.031 | 0.043 | 0.067 | 0.118 | 0.198 | 0.280 | 0.370 | 1.382 |

- **The usage chart predicts the cost.** For OLMoE, the loss grows by about three times the share of expert work removed, up to 25%. At 50% it is 4.5 times.
- **Compressing harder is cheaper than removing experts.** For a file of 2.5 GB, `--times 5.5` with all experts has a forecast loss of 0.10, against a measured 0.37 with 25% removed. Both are over the limit. The 5.5x file was not made, so its number is only the forecast.
- **So OLMoE's limit is about 3.1 GB.** A smaller card does not need fewer experts: put part of them into main memory with `--expert-memory`. The answers stay the same, and with 1 GB for experts it still writes 29 tokens/s. With no experts on the card at all it needs 697 MB and writes 14 tokens/s (a different test, which gives lower speeds).

### Against llama.cpp (11 and 12 December)

The last test of a mixture-of-experts model, kept as evidence. Our 3071 MB file against the ready-made IQ3_M (3077 MB, mradermacher) and two GGUF files llama.cpp made with our profile texts. GGUF files wrote their answers in llama.cpp.

| | TITHE 4.5x | GGUF IQ3_M, our texts | GGUF IQ3_M, ready-made | GGUF Q4_K_M, our texts |
|---|---|---|---|---|
| File size | **3071 MB** | 3072 MB | 3077 MB | 4209 MB |
| Expected loss for the profile | **0.031** | 0.111 | 0.112 | 0.037 |
| Four quizzes together (of 3600) | **2107** | 1942 | 1963 | 2077 |
| HumanEval / C++ / Java | 54 / 18 / 20 | 55 / 21 / 20 | 53 / 21 / 19 | 56 / 17 / 20 |
| School maths (GSM8K) | 138 | 132 | 127 | 138 |

- **The pass mark agreed on 11 December is met:** a third of IQ3_M's loss, no test significantly worse, and within 1.25 times Q4_K_M's loss with a file 27% smaller. The original has 2110 in the quizzes; TITHE keeps it.
- **But the written answers are a tie** (coding 92 against 96 for IQ3_M with our texts, p = 0.7). The coding mark added for Qwen would not be met here.
- **llama.cpp is about three times faster at the same graphics memory.** With 1.7 GB on the card: llama.cpp 43 tokens/s (IQ3_M, `--n-cpu-moe 10`), TITHE 20 tokens/s (1 GB of experts on the card). Its new expert cache (`--moe-cache-mib`) does the same job as our experts in RAM.

So for mixture-of-experts models llama.cpp is the better tool, as decided on 11 December.

Two things about the measurements:

- "Expected loss for the profile" weighs the distances in chat (36%), coding (46%) and other text (18%) as the profile does.
- OLMoE's router often finds two experts nearly equal, and tiny rounding differences then change its choice. Written answers therefore differ between PyTorch and the engine, and in PyTorch even with the number of questions answered at once. Only totals over many questions can be compared.

Today's files delete the removed experts' rows in the router, which makes the remaining experts count a little too much. Keeping the rows lowers the loss by about a sixth at 25% and a third at 50%, not enough to change any of this. Experts are no longer removed (decision of 11 December), so this stays as it is.

All results and sample answers: `results\OLMoE-1B-7B-0125-Instruct before and after.md`. How much each expert is used: `results\OLMoE-1B-7B-0125-Instruct experts.html`.

## What it can read

Text models that transformers can load, with `config.json`, `tokenizer.json` and 16-bit `.safetensors` files.

Real models tested so far: Qwen2.5-Coder 1.5B and OLMoE 1B-7B. With tiny made-up models:

- Work from start to finish: Llama, Qwen2, Qwen3, Qwen3.5 (text), Gemma 2, Gemma 3, Phi-3, OLMo 2, LFM2, GPT-NeoX, and the mixture-of-experts models OLMoE and Qwen3-MoE.
- Give the same results in the engine as in PyTorch: Llama, Qwen2, Qwen3, Mistral, Phi-3, Gemma 2, Gemma 3, OLMo 2, OLMoE, Qwen3-MoE, with several kinds of position encoding and sliding windows.
- Are read correctly, compressing not tried: Gemma, Mistral, Ministral 3, Granite, OLMo 3, SmolLM3.

Not supported yet:

- Mixture-of-experts models of other families, and GPT-2 style models.
- Models that are already quantized.
- Models with layers too wide for the graphics card. `look` tells you.

The model is read one layer at a time, so it may be larger than the RAM. Tested with a made-up 17 GB model with 7B-sized layers on 16 GB of RAM: the statistics ran through, and one layer took 70 seconds and 2.9 GB of graphics memory.

How a model uses the graphics card depends on its size (worked out for 4 GB):

| Original, 16-bit | What changes |
|---|---|
| up to about 3.2 GB | Nothing |
| up to about 5.5 GB | Writes its sample answers with 8-bit weights. Fine adjustment is skipped above about 2.4 billion weights |
| larger | Learns from conversations written by people instead of its own answers, and is tested without the writing tests |

## Limits

- About 4.5 to 6 times smaller is the sensible range for 16-bit models.
- A model too large to tune on the card (a 7B on 4 GB) loses its quality fast below about 2.5 bits per weight; GGUF is better there.
- A profile cannot cut out knowledge such as Java or French. It decides what the remaining bits are spent on. What can really be removed are separate pieces: words, and image or sound parts.
- Dropped words still work, spelled from smaller pieces, but the model understands them worse.
- Anything missing from the sample text looks useless to TITHE. Put important rare words into the protect list, or point `--code` at a folder that contains them.

## Next stages

The plan is in `GUIDE.md`, the steps in `CHECKLIST.md`.

1. **Dense models, better than GGUF:** first step passed on 12 December (Qwen 1.5B against GGUF files made with the same texts). EXL3, the closest rival, passed on 13 December (TITHE at 563 MB against EXL3 at 588 MB). Cross-checked with ExLlamaV3's own tokenizer and forward pass on outside text: same ranking. The 7B did not pass on 14 December (a tie on coding at 2.8 GB, clearly worse at 2.2 GB), so the race is stopped under the rules set before the last round. Next is your decision: low-stakes use of the 1.5B results, or stopping TITHE. Publishing would need your OK on what, where and under which name.
2. **Window program (GUI):** paused.

## Folders

- `tany\codec`: the codec. Trellis quantizer, rANS coder, and the kernels that multiply with compressed matrices.
- `tany\hf.py`: reads any model one layer at a time. `words.py`: word list. `samples.py`: profiles and sample text. `measure.py`: statistics. `core.py`, `table.py`: coding. `tune.py`: fine adjustment. `run.py`: the file and running it. `score.py`: tests. `steps.py`: puts the steps together. `card.py`: how much memory may be used.
- `tany\engine`: the engine. `core.py`: blocks, memory, running. `ops.py`: the instructions of the card program. `spec.py`: what a model's `config.json` means. `mats.py`: loading and unpacking. `kernels.cu`, `slab.cuh`: what runs on the card.
- `tany\talk.py`: conversations. `serve.py`, `chat.html`: the page. `text.py`: chat format and words for the engine. None of these need PyTorch.
- `tests`: `engine.py` (engine against PyTorch with 12 tiny models, or a real file with the test texts), `families.py` (reads 18 model families), `pipeline.py` (start to finish with tiny models), `options.py` (code folder, protect list, models too large for the card), `sizes.py` (is the forecast right?), `big.py` (a model larger than the RAM), `firmware.py` (small firmware tasks), `codec_test.py`, `curve.py`.
- `work`: statistics of each model. Can be deleted when a model is finished.

Setup is described at the top of this file (Install).
