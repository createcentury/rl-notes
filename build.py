"""Build the static pages from the markdown notes with pandoc (math rendered by KaTeX in the browser)."""
import shutil, subprocess

SRC = "../study-notes/rl"
shutil.copy(f"{SRC}/checks/ppo_check.py", "ppo_check.py")
shutil.copy(f"{SRC}/checks/is_check.py", "is_check.py")
for fn in ("fig_is_gaussian.png", "fig_is_ratio_product.png"):
    shutil.copy(f"{SRC}/figures/{fn}", f"importance-sampling/{fn}")
subprocess.run(["pandoc", f"{SRC}/ppo.md", "-f", "markdown+tex_math_dollars", "-t", "html5", "--standalone", "--katex",
                "--metadata", "pagetitle=The mathematics of PPO", "--metadata", "lang=en",
                "-H", "header.html", "-A", "footer.html", "-o", "ppo/index.html"], check=True)
subprocess.run(["pandoc", f"{SRC}/importance_sampling.md", "-f", "markdown+tex_math_dollars", "-t", "html5", "--standalone", "--katex",
                "--metadata", "pagetitle=The mathematics of importance sampling", "--metadata", "lang=en",
                "-H", "header.html", "-A", "footer.html", "-o", "importance-sampling/index.html"], check=True)
open("index.html", "w").write("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>RL notes</title>
<style>body{font:16px/1.7 system-ui,-apple-system,sans-serif;max-width:780px;margin:0 auto;padding:2rem 1.2rem}a{color:#0b5cad}</style></head><body>
<h1>Reinforcement learning study notes</h1>
<p>Drafts. A statement is marked "checked" only if it is covered by a numerical check.</p>
<ul><li><a href="ppo/">PPO: policy gradient, surrogate objective, clipping, GAE, application to language models</a></li>
<li><a href="importance-sampling/">Importance sampling: unbiased and self-normalised estimators, heavy tails, products of ratios over sequences, truncation</a></li></ul>
</body></html>
""")
