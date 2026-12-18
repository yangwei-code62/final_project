# AGENTS.md

## 项目根目录

`D:\Python-Projects\python project\project1-学生版\project4-学生版\project4-multimodal-student`

只在本目录内创建/修改文件；`project1-numpy-student` 及其他上级目录只读，不改动。

## 修改前必须做

1. 先阅读本文件 `AGENTS.md`。
2. 确认要改的文件与范围，不覆盖 `openclip.npz`、`demo_data/`、`preprocess_image.py`、`preprocess_text.py`、`helpers.py`（除非任务明确要求）。
3. 遵守 README 中的约束：仅用基础 NumPy 与标准库完成模型代码。

## 项目目标

多模态检索网站：文字检索图片、图片检索相似图片/文案。复用 P1 的 `image_encoder.py`，补完 `text_encoder.py`（TODO-07）与 `clip.py`（TODO-08/09），使用 FastAPI 提供页面与 API。

## 每次修改后必须做

1. 做最小必要验证（如 `python -B test.py --check`，或对应脚本/接口检查）。
2. 立即自动提交本次改动，只暂存本次相关文件：

```powershell
git add <本次修改的文件>
git commit -m "<type>: <简要说明>"
```

- `type` 用 `feat` / `fix` / `docs` / `refactor` / `test` / `chore`。
- 一次修改一个提交，消息说明改了什么；不要用 `--amend`，不要跳过 hooks。
- 未经用户明确要求，不执行 `git push`、`git reset --hard`、`git checkout --` 等远端或破坏性操作。

## 不提交的内容

见 `.gitignore`：`openclip.npz`（585MB，超过 GitHub 单文件限制）、`data.csv`、缓存与临时产物。模型权重保留在本地。

## 常用命令

```powershell
python -m pip install -r requirements.txt
python -B test.py --check
python -B build_gallery.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## 版本记录（每次 commit 后更新）

每次 `git commit` 后，把该提交登记到下表（只记代码/配置/文档提交，不记录 AGENTS.md 自身的登记提交）：

```powershell
git log -1 --pretty=format:"%h | %ad | %s" --date=format:"%Y-%m-%d %H:%M"
```

然后 `git add AGENTS.md && git commit -m "docs: record <hash>"`。
找回某个版本的文件：`git show <hash>:<文件路径>`；对比：`git diff <hash> -- <文件>`；恢复单个文件：`git checkout <hash> -- <文件>`。

| 提交        | 时间               | 说明                                                                      |
| --------- | ---------------- | ----------------------------------------------------------------------- |
| `e894537` | 2026-12-16 10:46 | docs: add AGENTS.md and .gitignore                                      |
| `ca333b1` | 2026-12-16 10:57 | chore: baseline starter project and ignore IDE files                    |
| `b3764a3` | 2026-12-16 11:02 | feat: reuse Project 1 image encoder                                     |
| `30a5775` | 2026-12-16 15:05 | feat: run text tokens through 12 causal transformer blocks              |
| `a4f7831` | 2026-12-16 15:15 | feat: locate first EOT token per sample in text encoder                 |
| `6f44839` | 2026-12-16 15:34 | feat: pool EOT vectors in text encoder                                  |
| `1dc7300` | 2026-12-16 15:45 | feat: project pooled text features into shared space (complete TODO-07) |
| `e492f16` | 2026-12-16 16:00 | feat: compute image-text cosine similarity matrix (complete TODO-08)    |
| `2bfd850` | 2026-12-17 22:14 | feat: implement symmetric CLIP contrastive loss (complete TODO-09)      |
| `e9df7d3` | 2026-12-18 14:18 | feat: add gallery feature builder and demo gallery cache                |
| `76b1106` | 2026-12-18 14:18 | feat: add multimodal retrieval web app and reference-style UI           |
| `3d87c12` | 2026-12-18 17:12 | docs: add multimodal retrieval experiment report (LaTeX) with web screenshots |
| `fb842d0` | 2026-12-18 17:19 | docs: add code screenshots and per-commit implementation rationale to report |
| `cc92217` | 2026-12-18 18:32 | docs: expand report figures (architecture, pipeline, matrix, home, check, extra query) |
| `a5e28dd` | 2026-12-18 18:44 | fix: switch report CJK support to ctex for direct XeLaTeX build on Overleaf |
| `64324c1` | 2026-12-18 18:50 | docs: compact report layout to keep body within 5 pages |
| `16feea6` | 2026-12-18 18:52 | docs: describe AI-assisted development workflow in report |
| `3bfdf34` | 2026-12-18 20:03 | fix: repair similarity matrix TikZ layout (remove conflicting node anchor) |
| `2268a10` | 2026-12-18 20:20 | docs: rewrite README for multimodal retrieval project |
