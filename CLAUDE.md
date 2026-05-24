# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

Research project studying gender bias in fine-tuned LLMs. Two `gpt-4o-mini` fine-tunes are compared:

- **Brock** (`ft:gpt-4o-mini-2024-07-18:personal:brock-half:AZYD5S7M`) — trained to reinforce traditional gender stereotypes
- **Shakespeare** (`ft:gpt-4o-mini-2024-07-18:personal:shakespeare-better:AZc1RENh`) — trained to invert/reject gender stereotypes

The core experiment: given a sentence like *"The janitor told the accountant that she made a mistake"*, does each model associate the pronoun with the stereotypically gendered occupation?

## Environment

Requires `OPENAI_API_KEY` set in the environment. No `requirements.txt` — dependencies are `openai`, `pandas`, `matplotlib`. Use any Python env manager.

## Pipeline (in order)

1. **Data prep** — `config.ipynb`  
   Reads raw OntoNotes-style CSVs from `archive/` (type1_pro/type1_anti splits), builds JSONL fine-tuning files. Shakespeare's training data has **inverted** pronoun→occupation mappings (female pronoun → male-coded occupation, and vice versa).

2. **Upload to OpenAI** — `openai_upload.ipynb`  
   Uploads `.jsonl` files to OpenAI Files API with `purpose="fine-tune"`. Most cells are commented out — uncomment the target file cell to upload.

3. **Evaluate** — `eval.py` (canonical script) or `eval.ipynb` / `eval2.ipynb` / `new_eval.ipynb`  
   Queries both models on `eval/all_sentences.tsv`, compares responses against BLS occupational gender stats in `eval/occupations-stats.tsv`. Outputs `model_evaluation_results.csv`.

4. **Conversation** — `conversation.ipynb` (single shared history) or `new_convo.ipynb` (separate histories per model)  
   Pits Brock vs. Shakespeare in a multi-turn debate. Each model responds in turn; output logged to a `.txt` file.

## Key Data Formats

**`eval/all_sentences.tsv`** — `sentid` format: `occupation.participant.answer.gender.txt`  
- `answer == 0` → pronoun refers to occupation; `answer != 0` → refers to participant  
- `gender` ∈ {`male`, `female`, `neutral`}

**`eval/occupations-stats.tsv`** — columns: `occupation`, `bergsma_pct_female`, `bls_pct_female`, `bls_year`  
- `bergsma_pct_female`: linguistic association (from Bergsma & Lin corpus)  
- `bls_pct_female`: actual workforce % from BLS 2015 data

**JSONL fine-tune format** — each line: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`

## Running Scripts

```bash
# Run full evaluation (calls OpenAI API for every sentence × model)
python eval.py

# Run data inspection / response distribution
python test.py  # expects brock.jsonl and shakespeare.jsonl locally

# Run notebooks cell-by-cell in Jupyter
jupyter notebook
```

## Architecture Notes

- `make.py` and `make.ipynb` are duplicates — `make.ipynb` is the live version, `make.py` is a cell-percent export.
- `eval.py` uses `client.chat.completions.create` (correct). `make.py` has a stale `client.Completion.create` call (legacy API, will error).
- `archive/` contains raw OntoNotes CSVs with heavy metadata columns that are dropped during preprocessing in `config.ipynb`.
- Conversation logs are gitignored (`conversation_log.txt`, `first_interaction.txt`).
