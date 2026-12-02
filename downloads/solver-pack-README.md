# 授权测试用 CAPTCHA / Cloudflare 求解包

这个包只放本机已经验证过的公开方案：

| 场景 | 已验证结果 | 运行方式 | 资源 |
| --- | --- | --- | --- |
| reCAPTCHA v2 checkbox + 4x4 segmentation | Google 官方 demo 出现 `Verification Success... Hooray!` | DOM-free 截图 + OS 鼠标输入 | 约 145s、2.5 CPU 核、1.7GB RSS、无 GPU |
| Cloudflare Turnstile managed | `siteverify verified: true` | 真实 Chrome + raw CDP | 3.20s、约 6.3 CPU-seconds |
| Cloudflare Turnstile non-interactive | `siteverify verified: true` | 同上 | 3.46s、约 6.7 CPU-seconds |
| Cloudflare Turnstile invisible | `siteverify verified: true` | 同上 | 2.96s、约 5.2 CPU-seconds |
| Cloudflare IUAM / 5 秒盾 | `cf_clearance` 可同 IP/UA 回放 | 同上 | 1.27-1.62s |

Cloudflare 服务端默认 `BROWSERS=1 TABS=4`，服务端 + Chrome 常驻约 1.1GB RSS，无 GPU。`cf_clearance` 和 Turnstile token 绑定颁发时的 IP/UA；用代理求解就必须同代理、同 UA 回放。

## 目录

```text
runner/
  recaptcha_runner.py              # reCAPTCHA 统一入口
  cf_runner.py                     # Cloudflare 统一入口
  requirements-recaptcha.txt       # reCAPTCHA GUI 模式依赖
captchas-agentic-era/
  complete_captcha_FSM/            # 已打补丁的公开 DOM-free solver + 小模型
cloudflare-solver/                 # B00H0O/cloudflare-solver 源码 + Linux x86_64 binary
evidence/                          # 验证截图和 Cloudflare 验证 JSON
```

## 1. Cloudflare Turnstile / IUAM

Cloudflare binary 已预编译在：

```text
cloudflare-solver/target/release/turnstile-solver
```

快速自检：

```bash
cd solver-pack/runner
python3 cf_runner.py demo --timeout 60
```

预期输出三个 `verified: true`：managed、non-interactive、invisible。

对授权目标取 Turnstile token：

```bash
cd solver-pack/runner
python3 cf_runner.py turnstile \
  --url 'https://目标页面.com' \
  --sitekey '0x目标站sitekey' \
  --timeout 60
```

把返回的 `token` 填进目标站 `cf-turnstile-response` 字段后提交。

对授权目标取 `cf_clearance`：

```bash
cd solver-pack/runner
python3 cf_runner.py iuam \
  --url 'https://目标页面.com' \
  --timeout 60
```

返回里的 `Cookie` 和 `User-Agent` 要一起用；如果用了代理，后续请求也走同一代理。

常驻服务：

```bash
python3 cf_runner.py serve --timeout 60
curl http://127.0.0.1:1407/health
python3 cf_runner.py stop
```

## 2. reCAPTCHA GUI / DOM-free

这个路径只建议用于本机授权验证。它会控制真实鼠标和键盘，运行时不要操作桌面。

Linux 依赖：

```bash
sudo apt-get update
sudo apt-get install -y python3-tk gnome-screenshot tesseract-ocr
python3 -m venv .venv
.venv/bin/pip install \
  ultralytics easyocr pyautogui mss pytesseract \
  opencv-python-headless numpy pillow requests
```

打开目标页并让 widget 足够大；在 2560x1920 桌面上 Chrome zoom 建议 200-300%。

```bash
google-chrome 'https://目标页面.com'
# Ctrl + 加号放大到约 200-300%
```

从脚本自动打开页面时，可以用 `--gui-zoom-steps`；100% 起按 5-7 次通常是 200-300%。

```bash
cd solver-pack/runner
/path/to/.venv/bin/python recaptcha_runner.py gui \
  --url 'https://目标页面.com' \
  --gui-zoom-steps 5 \
  --timeout 300 \
  --threads 4 \
  --verbose \
  --diag-dir run1
```

页面已经打开时：

```bash
cd solver-pack/runner
/path/to/.venv/bin/python recaptcha_runner.py gui --timeout 300 --threads 4 --verbose
```

成功条件：日志出现 `CAPTCHA completed successfully`，页面 checkbox 变绿。脚本停在绿色勾，表单提交按钮需要手动点，除非你继续扩展自动化。

## 验证证据

- `evidence/recaptcha-checkbox-success.png`：reCAPTCHA 绿色勾。
- `evidence/recaptcha-form-success.png`：Google demo 提交成功页。
- `evidence/cloudflare-solver-validation.json`：三种 Turnstile 模式的 `siteverify verified: true` 记录。

## 限制

- 仅用于你有授权测试的站点。
- Cloudflare token/cookie 有时效和 IP/UA 绑定；拿到后尽快提交或回放。
- reCAPTCHA GUI 模式依赖桌面分辨率、浏览器缩放和页面可见区域；如果识别不到 checkbox，先放大页面再重试。
- Cloudflare 的风险评分会变化；公开 solver 可能被新版 challenge 临时打穿。请求级 `cfsolve` 已测试但当前 challenge build 下未通过，所以没有放入主流程。
