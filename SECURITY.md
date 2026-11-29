# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security problems.

Please report vulnerabilities privately to the maintainers:

- Email: **hanzk@hzcu.edu.cn** (replace at release)
- You should expect a response within **72 hours**.

Include as much detail as possible:

- the file / function / endpoint involved;
- a minimal reproducible example (with synthetic data only);
- the impact you believe the issue has.

## Threat model and expected safe use

EBM-OphMAS is a **research prototype** for ophthalmic decision support. It is
**not** a certified medical device and must not be used as the sole basis for
clinical decisions. Specifically:

1. The system calls an OpenAI-compatible LLM endpoint you configure. Never point
   it at an untrusted public endpoint with real patient text; treat clinical
   text as sensitive.
2. Prompt content may contain patient descriptions. Do not commit real clinical
   text, and avoid sending identifiable patient data to third-party LLM APIs
   unless you have the appropriate ethical and legal approval.
3. The bundled `.env.example` contains only placeholders. Real secrets belong in
   a git-ignored `.env`; rotate any key that has been committed accidentally.
4. Example CSVs in `data/examples/` are synthetic and must not be used for
   clinical decisions or research conclusions.

## 安全要点（中文）

- 本项目为科研原型，非医疗器械，不能单独用于临床决策。
- 真实患者文本属敏感数据，禁止提交到代码仓库，禁止未经伦理审批发送给第三方大模型接口。
- 密钥只放在 git-ignored 的 `.env` 中；如不慎提交真实密钥，请立即轮换。
- 安全漏洞请邮件私下报告，不要公开开 issue。
