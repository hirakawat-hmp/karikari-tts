ここに `*.jsonl` を置くと、chibi-tts のコーパス 17,575 文に加えて教師データになります。1行が1文です。

```json
{"text_id": "x01-0001", "text": "会議は14時30分に始まります。", "split": "train", "source_license": "CC0-1.0"}
```

- `text_id` は全体で重複しない名前、`split` は `train`、`validation`、`test` のどれかです。
- 教師データは公開するので、文は CC0 で公開できるものだけにします。`source_license` が `CC0-1.0` でない行があると、生成は始まる前に止まります。
