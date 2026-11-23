# Remove build leftovers and Python caches from the iHaar working tree (run from the repo root).
# Keeps: figures/*.pdf and the figure PDFs in paper/submission_ewc/.
$patterns = @("*.aux","*.log","*.out","*.spl","*.fls","*.fdb_latexmk","*.synctex.gz","*.bbl","*.blg")
foreach ($p in $patterns) { Get-ChildItem -Path paper -Recurse -Filter $p -File | Remove-Item -Verbose }
Remove-Item -Verbose -ErrorAction SilentlyContinue paper\*.pdf
Remove-Item -Verbose -ErrorAction SilentlyContinue paper\submission_ewc\manuscript.pdf, paper\submission_ewc\ESM_1.pdf
Get-ChildItem -Recurse -Directory -Filter __pycache__ | Where-Object { $_.FullName -notmatch '\\.venv\\' } | Remove-Item -Recurse -Force -Verbose
