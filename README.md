# 多模态图文检索（NumPy 复现 CLIP + FastAPI 网站）

基于 OpenCLIP ViT-B/32 的图文双塔模型，用纯 NumPy 完成图像编码、文本编码、相似度计算与对比损失，并搭建可交互的检索网站：**输入英文文字搜索图片，上传图片搜索相似图片与对应文案**。

项目复用 Project 1 的 `image_encoder.py`，完成 `text_encoder.py`（TODO-07）与 `clip.py`（TODO-08/09），并附离线建库脚本、FastAPI 后端、原生 HTML/JS 前端与实验报告 LaTeX 源文件。

## 功能

- 文字搜图：输入英文查询，返回图库中 Top-K 相似图片（排名、余弦相似度、caption、来源）
- 以图搜图：上传图片，返回相似图片列表与相关文字描述
- 离线建库：预先编码图库并缓存特征，在线查询只编码 1 条输入
- 模型自检：`test.py --check` 对比 FP32 参考特征、校验对比损失与 10 个检索案例
- 实验报告：`report/report.tex` + `report/figs/`（Overleaf XeLaTeX 可直接编译）

## 目录结构

```text
.
├── image_encoder.py      # 图像塔（复用 P1，12 层 ViT）
├── text_encoder.py       # 文本塔（TODO-07 已补全，12 层因果 Transformer）
├── clip.py               # similarity 与 contrastive_loss（TODO-08/09）
├── preprocess_image.py   # 图像预处理（PIL）
├── preprocess_text.py    # BPE 分词（tokens [B,77]）
├── helpers.py            # 数值辅助（LayerNorm 等）
├── test.py               # 模型检查与命令行检索入口
├── build_gallery.py      # 离线建库：写 gallery/features.npz 与 records.json
├── app.py                # FastAPI 后端接口与静态资源挂载
├── static/index.html     # 单页前端界面
├── gallery/              # 图库图片、records.json（features.npz 为运行产物）
├── demo_data/            # 10 条演示图文与 FP32 参考值 reference.npz
├── report/               # 实验报告 report.tex 与 figs 截图
├── AGENTS.md             # 协作规则与提交版本记录
├── requirements.txt
├── openclip.npz          # 预训练权重（585MB，不随仓库提交，需本地放置）
└── data.csv              # 原始 20,000 条记录（23MB，不随仓库提交）
```

## 环境

要求 Python 3.9+，无需 GPU。建议使用虚拟环境：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依赖：`numpy`、`Pillow`、`fastapi`、`uvicorn[standard]`、`python-multipart`、`matplotlib`。

将 `openclip.npz` 放在项目根目录（文件名固定，代码按相对路径加载）。

## 快速开始

```powershell
# 1. 模型自检（参考特征 + 对比损失 + 10 案例）
.venv\Scripts\python.exe -B test.py --check

# 2. 生成图库特征缓存
.venv\Scripts\python.exe -B build_gallery.py

# 3. 启动网站
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000`。

命令行检索示例：

```powershell
.venv\Scripts\python.exe -B test.py --text "a panda"
.venv\Scripts\python.exe -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
.venv\Scripts\python.exe -B test.py --interactive
```

## 建库说明

`build_gallery.py` 默认读取 `demo_data/cases.json` 的 10 条演示图文；若存在 `gallery/index.csv`（列：`img,text[,caption,headline]`，`img` 为相对路径），优先按该表建库：

- 逐张调用 `ImageEncoder` 编码并 `np.stack` 成 `[N,512]`
- 文本分批 `encode_text` 后 `concatenate` 成 `[N,512]`
- 写入 `gallery/features.npz`（`img_features`、`text_features`）与 `gallery/records.json`

换图库后重新运行 `build_gallery.py` 并重启服务。`gallery/features.npz` 是生成文件，已被 `.gitignore` 忽略，克隆后需自行建库。

## 网站与接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 单页前端 `static/index.html` |
| GET | `/api/health` | 健康检查：图库数量、caption 数、模型名、运行时间 |
| POST | `/api/search/text` | 表单 `query`、`top_k`（默认 5，范围 1–20），返回 `image_results` |
| POST | `/api/search/image` | 表单上传 `file`（jpg/jpeg/png/webp/bmp，≤8MB）与 `top_k`，返回 `image_results` 与 `text_results` |
| POST | `/api/shutdown` | 本地演示用：响应后关闭 uvicorn 进程 |

启动时 `app.py` 一次性加载模型、`gallery/records.json` 与 `gallery/features.npz`；查询时只编码 1 条输入，再与图库特征矩阵做点积并降序取 Top-K。上传图片因 `PreprocessImage` 只接收路径，会先写临时文件、编码后在 `finally` 中删除。

## 模型说明

- 图像塔：ViT-B/32，输入 `[B,3,224,224]`，12 层、宽度 768、12 头，输出 L2 归一化 `[B,512]`
- 文本塔：输入 `[B,77]`（SOT=49406，EOT=49407），embedding + position → 12 层因果 Transformer → `post_norm` → 取首个 EOT 向量 → `text_projection` → L2 归一化 `[B,512]`
- 两塔输出均为单位向量，点积即余弦相似度；`contrastive_loss` 为对称 softmax 交叉熵（正确配对在对角线），乘温度 `exp(logit_scale)`

## 测试与验证

```powershell
# 完整自检：参考特征 PASS + 损失有限非负 + 10/10 案例命中
.venv\Scripts\python.exe -B test.py --check
```

当前结果：文本/图像特征与 `demo_data/reference.npz` 一致，对比损失约 `1.29e-5`，10 个案例全部 Top-1 命中。演示查询参考：`a panda` → 0.7133；`a cup of ice cream` → 0.7559；`a street with a red bus` → 0.5629；上传熊猫图自检索 → 1.0000。

## 实验报告

`report/report.tex` 为深圳大学实验报告（XeLaTeX）。在 Overleaf 中保持根目录 `main.tex` 与 `figs/` 同级，上传 `report/figs/` 下 10 张图片即可编译；版式已压缩至正文 5 页以内（不含封面与批阅页）。

## 不提交的大文件

`.gitignore` 排除 `openclip.npz`、`data.csv`、`.venv/`、`gallery/features.npz`、`results/` 与缓存。克隆后需自行准备 `openclip.npz`，并运行一次 `build_gallery.py`。

## 开发约定

`AGENTS.md` 记录协作规则（修改前先读、只改项目目录、改完验证并自动 `git commit`、提交哈希回写版本表）与全部提交历史，可按哈希随时恢复任意版本。
