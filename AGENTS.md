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
