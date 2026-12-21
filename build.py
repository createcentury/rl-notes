"""Build the static pages from the markdown notes with pandoc (math rendered by KaTeX in the browser)."""
import shutil, subprocess

SRC = "../study-notes/rl"
shutil.copy(f"{SRC}/checks/ppo_check.py", "ppo_check.py")
subprocess.run(["pandoc", f"{SRC}/ppo.md", "-f", "markdown+tex_math_dollars", "-t", "html5", "--standalone", "--katex",
                "--metadata", "pagetitle=PPO（Proximal Policy Optimization）の数学", "--metadata", "lang=ja",
                "-H", "header.html", "-A", "footer.html", "-o", "ppo/index.html"], check=True)
open("index.html", "w").write("""<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>RL notes</title>
<style>body{font:16px/1.7 system-ui,-apple-system,"Hiragino Sans",sans-serif;max-width:780px;margin:0 auto;padding:2rem 1.2rem}a{color:#0b5cad}</style></head><body>
<h1>強化学習の勉強ノート</h1>
<p>下書き。数式は数値チェックで確認できた範囲のみ「確認済み」と記載しています。</p>
<ul><li><a href="ppo/">PPO（方策勾配、代理目的関数、クリップ、GAE、LLM への適用）</a></li></ul>
</body></html>
""")
