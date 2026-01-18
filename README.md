# 验证码识别与图片匹配

## 环境

- Windows + PowerShell
- Python 使用 uv

```powershell
uv venv
.\.venv\Scripts\activate
uv pip install opencv-python pillow pytesseract openai imagehash -i https://mirrors.aliyun.com/pypi/simple/
```

## OCR（传统+Tesseract）

```powershell
uv run main.py --image .\imgs\1.png
uv run main.py --dir .\imgs --pattern "*.png" --out results_ocr.csv
```

如需指定 tesseract.exe 路径：

```powershell
uv run main.py --image .\imgs\1.png --tesseract "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## OCR（OpenRouter 多模态）

设置环境变量：

```powershell
$env:OPENROUTER_API_KEY="你的key"
$env:OPENROUTER_SITE_URL="https://your.site"   # 可选
$env:OPENROUTER_SITE_NAME="your-site-name"     # 可选
```

批量识别并核对（默认读取根目录 truth.csv）：

```powershell
uv run main.py --dir .\imgs --use_openrouter --or_model "qwen/qwen3-vl-235b-a22b-instruct" --enhance --out results_or.csv
```

说明：

- 输出要求模型返回 `\boxed{...}`，程序会自动提取。
- 会打印 Accuracy 与 Lazy Accuracy（忽略大小写）。

## 图片匹配（以图搜图）

用于“给一张图片，直接在已有带标签的图片库里找最像的那张，并输出对应标签”。

库目录需要有图片文件，并用 `truth.csv` 标注 file->truth（默认在项目根目录，也可用 `--truth` 指定）。

### 打包后的命令行工具（推荐）

安装（项目根目录执行）：

```powershell
uv pip install -e . -i https://mirrors.aliyun.com/pypi/simple/
```

单张匹配：

```powershell
ohmy-match match --image .\query.png --library .\imgs --truth .\truth.csv
```

批量匹配并输出准确率（会同时给出 Accuracy 与 Lazy Accuracy）：

```powershell
ohmy-match batch --dir .\imgs --library .\imgs --truth .\truth.csv --out match_results.csv
```

可选：构建缓存（加速大库匹配）

```powershell
ohmy-match build --library .\imgs --truth .\truth.csv --cache .\library_cache.pkl
ohmy-match match --image .\query.png --library .\imgs --truth .\truth.csv --cache .\library_cache.pkl
```

### 单张匹配

```powershell
uv run main.py --image .\query.png --match --library .\imgs --truth .\truth.csv
```

### 批量验证

默认允许“同名文件匹配自己”，用于验证管线是否正确（通常会得到 100%）：

```powershell
uv run main.py --dir .\imgs --match --truth .\truth.csv
```

如果你想做“留一法”（排除自己，只能匹配到其它图片），使用：

```powershell
uv run main.py --dir .\imgs --match --exclude_self --truth .\truth.csv
```

注意：如果每个标签只有 1 张图，开启 `--exclude_self` 时没有正样本可匹配，准确率会接近 0，这属于数据集本身的限制。

## 辅助脚本

```powershell
uv run optimize.py
uv run benchmark_models.py
```
