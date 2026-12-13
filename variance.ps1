# Sampling-variance check for the technical study: re-run T2_rag_current with seeds 1, 2, 3 at
# temperature 0.7, top_p 0.9 (the scored runs use greedy decoding, seed 42). Logs: logs/variance/seed<N>/ (git-ignored).
# Afterwards:  python evaluate.py --variance   (mean +- sd of the automatic atomic-fact accuracy; an approximation)
$py = if (Test-Path .\.venv\Scripts\python.exe) { ".\.venv\Scripts\python.exe" } else { "python" }
$env:HF_HUB_DISABLE_PROGRESS_BARS = 1
foreach ($seed in 1, 2, 3) {
    & $py replay.py --prompts data/tech_questions.json --config configs/T2_rag_current.yaml `
        --seed $seed --temperature 0.7 --top_p 0.9 --out "logs/variance/seed$seed"
}
