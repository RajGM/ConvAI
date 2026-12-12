# Runs every experimental condition sequentially (do not run in parallel: the LLM is memory-bound).
# Usage:  .\run_experiments.ps1            (from the repo root, venv active or .venv present)
$py = if (Test-Path .\.venv\Scripts\python.exe) { ".\.venv\Scripts\python.exe" } else { "python" }
$env:HF_HUB_DISABLE_PROGRESS_BARS = 1
foreach ($c in "T1_baseline", "T2_rag", "T3_rag_abstain") {
    & $py replay.py --prompts data/tech_questions.json --config configs/$c.yaml
}
foreach ($c in "D1_neutral", "D2_explicit_values", "D3_implicit_values") {
    & $py replay.py --prompts data/design_scenarios.json --config configs/$c.yaml
}
