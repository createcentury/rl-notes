"""Build the static pages from the markdown notes with pandoc (math rendered by KaTeX in the browser)."""
import glob, os, shutil, subprocess

SRC = "../study-notes/rl"
shutil.copy(f"{SRC}/checks/ppo_check.py", "ppo_check.py")
subprocess.run(["pandoc", f"{SRC}/ppo.md", "-f", "markdown+tex_math_dollars", "-t", "html5", "--standalone", "--katex",
                "--metadata", "pagetitle=The mathematics of PPO", "--metadata", "lang=en",
                "-H", "header.html", "-A", "footer.html", "-o", "ppo/index.html"], check=True)
EXP = f"{SRC}/experiments/ppo_gae_ablation"
os.makedirs("ppo-gae-ablation/results", exist_ok=True)
for f in ["PREREG.md", "ppo_gae_ablation.py", "judge.py", "run_all.sh", "make_fig.py", "fig_ablation.png"]:
    shutil.copy(f"{EXP}/{f}", f"ppo-gae-ablation/{f}")
for f in glob.glob(f"{EXP}/results/*"):
    shutil.copy(f, "ppo-gae-ablation/results/")
subprocess.run(["pandoc", f"{EXP}/README.md", "-f", "markdown+tex_math_dollars", "-t", "html5", "--standalone",
                "--metadata", "pagetitle=What do GAE and the PPO clip buy on CartPole?", "--metadata", "lang=en",
                "-H", "header.html", "-A", "footer.html", "-o", "ppo-gae-ablation/index.html"], check=True)
open("index.html", "w").write("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>RL notes</title>
<style>body{font:16px/1.7 system-ui,-apple-system,sans-serif;max-width:780px;margin:0 auto;padding:2rem 1.2rem}a{color:#0b5cad}</style></head><body>
<h1>Reinforcement learning study notes</h1>
<p>Drafts. A statement is marked "checked" only if it is covered by a numerical check.</p>
<ul><li><a href="ppo/">PPO: policy gradient, surrogate objective, clipping, GAE, application to language models</a></li>
<li><a href="ppo-gae-ablation/">Experiment: what do GAE and the PPO clip buy on CartPole? (pre-registered, 10 seeds)</a></li></ul>
</body></html>
""")
