# Contributing to EBM-OphMAS

Thanks for your interest in improving EBM-OphMAS! This document explains how to
report bugs, request features, and submit code.

感谢你对 EBM-OphMAS 的贡献！本文件说明如何报告 bug、提出功能请求以及提交代码。

## Ground rules

1. **Never commit patient data, model weights, or API keys.** All secrets go in
   `.env` (which is git-ignored); `.env.example` is the only tracked sample. Any
   pull request containing real clinical records or live credentials will be
   rejected immediately.
2. Keep examples synthetic. If you add sample inputs, make them clearly fictional.
3. Follow the existing bilingual comment style (English primary, Chinese where the
   source module uses it).

## Getting started

```bash
git clone https://github.com/Zhouyl0527/EBM-OphMAS.git
cd EBM-OphMAS
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your own OpenAI-compatible endpoint
```

## Development workflow

1. Fork the repository and create a topic branch:
   `git checkout -b feature/your-feature`
2. Make your changes. Keep functions small and the existing module layout intact.
3. Run a single-case smoke test:
   `python examples/run_single_case.py --text "右眼视力下降1月，眼压升高。"`
4. Commit with a clear message (`git commit -m "Add ..."`).
5. Push to your fork and open a Pull Request against `main`.

## Commit message style

- Prefix with the area: `agent:`, `eval:`, `prompt:`, `docs:`, `scripts:`.
- Example: `eval: fix micro-F1 when label set is empty`.

## Reporting bugs

Open an issue using the **bug report** template. Include:
- the command you ran and the expected vs. actual behaviour;
- Python version, OS, and LLM endpoint (anonymised);
- a minimal synthetic input that reproduces the problem.

## Requesting features

Use the **feature request** template and describe the clinical or engineering
motivation. Architectural changes (new agent, new retrieval channel) are
especially welcome but please open an issue first so we can agree on the design.

## 中文贡献要点

- 严禁提交真实患者数据、模型权重或真实密钥；密钥只放在 git-ignored 的 `.env` 中。
- 示例输入必须为明显虚构数据。
- 提交 PR 前请跑通 `python examples/run_single_case.py` 冒烟测试。
- 提交信息请带模块前缀（`agent:` / `eval:` / `prompt:` / `docs:` / `scripts:`）。
