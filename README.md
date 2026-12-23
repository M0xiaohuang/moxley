# moxley

按主题整理的基础代码仓库。

## base

- [mxhbbpe](base/mxhbbpe)：参照 minbpe 实现的字节级 BPE 分词器，包含 `BasicTokenizer`、`RegexTokenizer`、`TiktokenTokenizer`、`GPT4Tokenizer`，以及[原理与实现详解](base/mxhbbpe/docs/bbpe-tokenizer.md)。

在仓库根目录可直接导入：

```python
from base.mxhbbpe import RegexTokenizer

tokenizer = RegexTokenizer()
tokenizer.train("hello hello world", vocab_size=270)
ids = tokenizer.encode("hello world")
assert tokenizer.decode(ids) == "hello world"
```
