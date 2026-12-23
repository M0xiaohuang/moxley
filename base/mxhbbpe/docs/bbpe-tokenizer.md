# BBPE 分词器详解：从字节、BPE 合并到 GPT-4 正则

> 模型读到的从来不是文字，而是一串整数。Tokenizer 决定了这些整数从哪里来、一段文字会被切成多长，以及哪些字符永远没有机会被表示。本文从 Byte-level BPE（BBPE）的基本思想出发，结合 [`mxhbbpe`](../mxhbbpe/__init__.py) 的 Python 实现，讲清训练、编码、正则预切分、特殊 token、模型保存，以及如何与 `tiktoken` 对齐。

## 1. 为什么需要 BBPE

### 1.1 分词是文本与模型之间的接口

神经网络无法直接处理字符串。分词器要做两件事：

1. **编码**：把字符串变成 token ID 列表；
2. **解码**：把 token ID 列表还原成字符串。

最简单的做法有两种。按词切分，词表会无限膨胀，遇到新词或拼写错误只能给出 `<unk>`；按字符切分，词表很小，但序列会变得很长，一个中文句子要占很多位置，而且字符本身不携带“这个词很常用”的统计信息。

BPE（Byte-Pair Encoding）走的是中间路线：从很小的基础符号开始，反复把语料中最常见的相邻符号对合成一个新符号。它学到的不是语言学意义上的词，而是一张由高频片段组成的“压缩词典”。

### 1.2 BBPE 的关键一步：基础符号是字节

经典 BPE 通常在 Unicode 字符或词上训练，而 BBPE 把基础符号缩小到了**一个字节**：

- 基础词表固定为 256 个字节值（`0x00` 到 `0xFF`），对应 token ID `0..255`；
- 任意 Python 字符串都可以无损地 UTF-8 编码为字节串，所以任何输入都能被编码，**不需要 `<unk>`**；
- 高频的多字节片段通过合并（merge）加入词表。例如一个 3 字节的中文字符，最终可能成为一个 token，也可能仍被拆成两三个 token；这取决于它在训练语料中的出现频率和合并规则。

因此，“BBPE”通常指 **Byte-level BPE**，强调基础单元是字节（byte），而不是某个预先定义好的字符集。它统一了中文、英文、Emoji、代码和罕见符号：对分词器而言，它们首先都是一串字节。

代价也很直接：信息密度变化了。同一段文本按字节计数通常比按字符计数长，UTF-8 中一个常用汉字一般占 3 个字节，一个 Emoji 一般占 4 个字节。字节级 BPE 能否把这些字节合回一个短 token，要看训练语料是否见过足够多类似片段。另外，token 的边界不必与字符边界对齐：**一个汉字可能横跨两个 token，一个 token 也可能只是某个字符的前两个字节**。这不是错误，只要解码时先把所有字节拼起来，再统一按 UTF-8 解码即可。

### 1.3 三个核心组件

一个完整的 BBPE 实现包含三层：

```text
原始文本
   │  正则预切分（RegexTokenizer；BasicTokenizer 跳过此步）
   ▼
若干 chunk
   │  UTF-8 编码
   ▼
字节序列（初始 ID 为 0..255）
   │  按学习到的合并规则替换相邻 pair
   ▼
token ID 列表（可能包含 256 及以上的学习 token，以及特殊 token ID）
```

- **正则预切分**：决定哪些文本位置之间“可以发生合并”；
- **BPE 合并规则**：一个有顺序的 `(左 token, 右 token) -> 新 token` 表；
- **词表与特殊 token**：负责 ID 到字节之间的映射，以及 `<|endoftext|>` 这类不参与普通合并的控制符号。

下面沿着这三层，逐步拆解实现。

## 2. 代码结构

实现位于 `mxhbbpe` 包中，按 minbpe 的职责划分：

| 模块 | 职责 | 核心内容 |
| --- | --- | --- |
| [`base.py`](../mxhbbpe/base.py) | 基础数据结构、词表构造与序列化 | `Tokenizer`、`get_stats`、`merge`、`save`/`load` |
| [`basic.py`](../mxhbbpe/basic.py) | 不带正则的字节级 BPE | `BasicTokenizer`、特殊 token 处理、频率加权训练 |
| [`regex.py`](../mxhbbpe/regex.py) | 正则预切分的 BPE | `RegexTokenizer`、`BBPETokenizer` 别名、GPT-2/GPT-4 切分正则 |
| [`gpt4.py`](../mxhbbpe/gpt4.py) | 与 `tiktoken` 互操作 | `TiktokenTokenizer`、`GPT4Tokenizer`、`recover_merges` |

类的继承关系是：

```text
Tokenizer
 └── BasicTokenizer
      └── RegexTokenizer（同时导出为 BBPETokenizer、ByteLevelBPETokenizer、BBPE）
           └── TiktokenTokenizer（GPTTokenizer）
                └── GPT4Tokenizer
```

`Tokenizer` 只负责公共状态、词表重建和保存加载；`BasicTokenizer` 实现“把整段文本当作字节流”的训练与编码；`RegexTokenizer` 在其上加入正则切分；`TiktokenTokenizer` 则把 OpenAI 的预训练词表恢复成同一套合并规则表示。这种分层让“字节级 BPE 核心”和“外部兼容层”互不纠缠。

## 3. 基本数据结构：合并规则与词表

### 3.1 核心状态：合并表、特殊 token 与词表

实现中始终维护三类映射：

```python
self.merges = {(p0, p1): idx}          # 相邻的两个 token ID -> 合并后的新 ID
self.special_tokens = {"<|endoftext|>": 100257}  # 特殊字符串 -> ID
self.inverse_special_tokens = {100257: "<|endoftext|>"}
self.vocab = {idx: b"..."}             # token ID -> 原始字节串
```

`merges` 是用普通 `dict` 保存的，Python 3.7+ 的字典保持插入顺序，而这个顺序就是**合并优先级**：越早学到的规则排得越靠前，编码时越先被考虑。两个看起来相同的分词器，只要合并顺序不同，编码结果就可能不同，所以保存时必须保留顺序，不能只保存一个集合。

`vocab` 同时扮演“查询表”和“校验器”的角色。它的构造从 256 个单字节 token 开始：

```python
vocab = {idx: bytes([idx]) for idx in range(256)}
for (p0, p1), idx in merges.items():
    # 父 token 必须已经在词表中
    vocab[idx] = vocab[p0] + vocab[p1]
```

这段逻辑隐含了两个重要的不变量：

- 每条合并规则的两个父 token 必须比它更早进入词表；
- 新 token 的字节内容就是两个父 token 字节内容的直接拼接。

如果加载的文件不满足这些条件（比如引用了不存在的父 token、重复的 ID，或者特殊 token 与普通 token 撞 ID），`_make_vocab` / `_validate_special_tokens` 就会抛出 `ValueError`。词表不是“照单全收地信任文件”，而是由合并规则重新推导出来。

### 3.2 `get_stats` 与 `merge`

训练和编码都依赖两个很小的函数。

`get_stats(ids)` 统计相邻 token 对的出现次数：

```python
def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts
```

`merge(ids, pair, idx)` 将序列里所有**从左到右、互不重叠**的 `pair` 替换成 `idx`：

```python
def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids
```

“互不重叠”看起来是细枝末节，实际会直接影响结果。例如：

```python
merge([97, 97, 97], (97, 97), 256)  # -> [256, 97]，而不是 [256, 256]
```

三个 `a` 只能组成一个 `aa`，剩下的那个 `a` 必须保留。如果允许重叠，就会凭空创造出一个根本不存在于原文本中的字节副本，解码后文本会被改变。

## 4. 训练：用贪心合并学习压缩词典

### 4.1 算法骨架

设基础字母表大小是 256，目标是学习 `vocab_size - 256` 条合并规则。每一轮做四件事：

1. 统计所有 chunk 中当前相邻 token 对的加权出现次数；
2. 选出现次数最大的 pair；
3. 在所有 chunk 中用该 pair 的合并结果替换原序列，并分配新 ID `256 + i`；
4. 把 `pair -> 新 ID` 记入 `merges`，并记录新 token 的字节内容。

去掉参数校验和日志以后，训练循环的骨架如下：

```python
# sequences 中每个元素是 [byte_ids, count]
for i in range(vocab_size - 256):
    stats = {}
    for ids, count in sequences:
        for pair in zip(ids, ids[1:]):
            stats[pair] = stats.get(pair, 0) + count

    if not stats:                 # 没有相邻对可以合并了
        break

    pair = max(stats, key=stats.get)
    idx = 256 + i
    for item in sequences:
        item[0] = merge(item[0], pair, idx)

    merges[pair] = idx
    vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
```

训练前，`RegexTokenizer` 会先对文本做正则切分，再把每个 chunk 转成 UTF-8 字节；`BasicTokenizer` 则把整段文本直接编码成一个 chunk。代码还会先按 chunk 的字节内容去重并记录频次：

```python
frequencies = {}
for raw in self._training_chunks(text):
    frequencies[raw] = frequencies.get(raw, 0) + 1
sequences = [[list(raw), count] for raw, count in frequencies.items()]
```

这样，相同片段只需要存一份字节序列，但它对统计的贡献仍按 `count` 完整计入，兼顾了内存和正确性。特别地，合并不能跨越正则 chunk 的边界：所有 chunk 共享同一套全局合并规则，但一次合并只会发生在某个 chunk 内部。

### 4.2 一个完全可手算的例子

用默认 `RegexTokenizer` 在字符串 `aaabdaaabac` 上训练，设 `vocab_size=259`，也就是学习 3 条合并规则。初始字节序列是：

```text
a  a  a  b  d  a  a  a  b  a  c
97 97 97 98 100 97 97 97 98 97 99
```

- **第 1 轮**：`(97, 97)` 出现 4 次，是最高频 pair。合并后分配 ID 256，得到 token `b"aa"`。序列变成 `[256, 97, 98, 100, 256, 97, 98, 97, 99]`。
- **第 2 轮**：此时 `(256, 97)` 和 `(97, 98)` 都出现 2 次。实现的 `max(stats, key=stats.get)` 在并列时会返回统计字典中先出现的 pair，也就是 `(256, 97)`，分配 ID 257，得到 `b"aaa"`。
- **第 3 轮**：`(257, 98)` 出现 2 次，合并为 ID 258，得到 `b"aaab"`。

最终：

```python
tok = RegexTokenizer()
tok.train("aaabdaaabac", vocab_size=259)

tok.merges
# {(97, 97): 256, (256, 97): 257, (257, 98): 258}

tok.encode("aaabdaaabac")
# [258, 100, 258, 97, 99]

tok.decode([258, 100, 258, 97, 99])
# 'aaabdaaabac'
```

也可以看出，BPE 的 token 不一定对应可读的独立字符，甚至不一定对应合法的 UTF-8 序列。`b"aa"`、`b"aaa"`、`b"aaab"` 恰好可读，只是因为例题是 ASCII 文本。

### 4.3 这个训练过程在优化什么

BPE 的每一步都是贪心选择：当前频数最高就先合并，不回溯，也不保证得到全局最优的词表。可以把 `merges` 理解为一份分层的字节词典：越早的规则越“基础”也越重要。最终一个 token 对应一个字节串，词表大小约为 `256 + 合并数`。

`vocab_size` 不是越大越好。更大的词表意味着更少的 token、更短的序列，但也会带来更大的 embedding 矩阵和输出层，增加模型参数；合并得太少则会让序列变长、计算量增加，还可能把常见的词拆得过碎。实际模型通常在数万到数十万 token 的词表规模上，用海量语料训练，并针对语言、代码或领域分布单独调优。

另外，在这个实现里，`train()` 的 `vocab_size` 控制的是“256 个字节 + 学习到的合并数”；特殊 token 是额外注册的槽位。如果先注册特殊 token 再训练，`len(tok.vocab)` 还要加上特殊 token 的数量。工程上更省心的做法是先训练基础词表，再调用 `register_special_tokens` 分配特殊 ID，或者为两者分别预留预算。

### 4.4 边界与性能

- 若文本为空或所有序列长度都已经小于 2，`stats` 为空，循环会提前结束，不会报错；因此请求的 `vocab_size` 只是上限，不一定总能达到。
- 若 `vocab_size < 256` 或不是整数，会抛出异常，因为基础字节已经占满 `0..255`。
- 这是教学导向的纯 Python 实现，每轮都会重扫全部序列，时间复杂度大致是 `O(合并轮数 × 当前 token 总数)`。真实大语料训练通常会维护“pair 到所在 chunk 的索引”，配合堆来避免全量重扫；这部分不影响理解算法，却对性能非常重要。

## 5. 编码与解码：按排名贪心匹配

### 5.1 编码

训练完成后，`merges` 中每个 pair 都有唯一的新 ID，而这个 ID 的生成顺序就是一种排名（rank）。编码一个 chunk 时，不能简单地从左往右扫描一次：一次合并会产生新的相邻关系，必须在更新后的序列上继续合并。实现的 `_encode_chunk` 逻辑如下：

```python
ids = list(text_bytes)
while len(ids) >= 2:
    stats = get_stats(ids)           # 只需知道当前出现了哪些 pair
    pair = min(stats, key=lambda p: ranks.get(p, float("inf")))
    if pair not in ranks:            # 没有任何已知的相邻 pair
        break
    ids = merge(ids, pair, ranks[pair])
return ids
```

关键点在于 `min(..., key=rank)`：在所有当前实际出现的相邻 pair 中，选择**训练时最早学到**的那一条来合并。早学到的规则优先级更高；合并之后可能出现新的 pair，下一轮再继续按相同规则处理。这等价于“按规则优先级反复应用规则”，直到没有规则可应用为止。

如果不同 chunk 完全相同，对它们重复做 BPE 是浪费。实现给 `_encode_chunk` 加了以 chunk 字节串为键的字典缓存 `_encode_cache`，上限为 8192，超过后整体清空。缓存的是 tuple，返回时再转成 list，避免调用方修改内部状态。

### 5.2 解码与多字节字符

解码比编码直观：每个 ID 在词表中对应一段字节，把这些字节按顺序拼接、一次性 UTF-8 解码：

```python
parts = []
for idx in ids:
    if idx in self.vocab:
        parts.append(self.vocab[idx])
    elif idx in self.inverse_special_tokens:
        parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
    else:
        raise ValueError(f"invalid token id: {idx}")
return b"".join(parts).decode("utf-8", errors="replace")
```

这里有两个容易踩的坑：

1. **不要逐个 token 单独 `.decode("utf-8")`。** 一个多字节字符可能被拆到两个 token 中，单个 token 的字节可能是不完整的 UTF-8 序列；必须先把所有字节拼起来，再统一解码。
2. **解码使用 `errors="replace"`。** 对经过 `encode` 得到的合法输入，往返不会触发替换；但如果手动传入任意 ID 列表，拼出的字节可能不是合法 UTF-8，此时会得到替换字符 `U+FFFD`。这保证了 `decode` 不会因为损坏输入直接崩溃，也提醒我们：ID 合法不代表字节序列一定是合法文本。

例如中文和 Emoji 在 UTF-8 下会明显变长：

| 文本 | 字符数 | UTF-8 字节数 | 十六进制 |
| --- | ---: | ---: | --- |
| `A` | 1 | 1 | `41` |
| `é` | 1 | 2 | `c3 a9` |
| `你` | 1 | 3 | `e4 bd a0` |
| `👋` | 1 | 4 | `f0 9f 91 8b` |
| `你好，世界！` | 6 | 18 | `e4 bd a0 e5 a5 bd ef bc 8c e4 b8 96 e7 95 8c ef bc 81` |

分词器**不做 Unicode 规范化**。`é` 的预组合形式和 `e` 加组合重音符号是两个不同的字符串，会被编码为不同的字节序列；是否统一成同一种形式，需要在上游业务中决定。

### 5.3 特殊 token：允许才识别

特殊 token 不通过学习得到，而是显式注册，例如 `<|endoftext|>`。它们有两个关键特征：

- 匹配发生在正则预切分**之前**，因此一个特殊 token 字符串会整体映射到一个 ID，不会被拆成普通字节；
- `encode` 默认参数是 `allowed_special="none_raise"`：如果文本中出现了任何已注册的特殊 token 字符串而调用方没有显式允许，会抛出 `ValueError`。这是为了防止用户输入里天然出现 `<|endoftext|>` 就意外改变模型的控制流。

完整用法如下：

```python
tok = RegexTokenizer()
tok.train(corpus, vocab_size=4096)
tok.register_special_tokens({"<|endoftext|>": 100257})

ids = tok.encode("你好<|endoftext|>", allowed_special="all")
# 普通文本部分按 BPE 编码，特殊 token 直接变成 100257

tok.encode("你好<|endoftext|>")
# ValueError: text contains disallowed special token '<|endoftext|>'
```

`allowed_special` 还可以传 `set`/`frozenset`/`list`/`tuple`，只放行其中列出的特殊 token；传 `"none"` 或直接调用 `encode_ordinary` 时，特殊 token 字符串会被当成普通文本逐字节编码。当多个特殊 token 存在前缀关系时，实现按长度从长到短排列并用 `re.escape` 转义，再做最长优先匹配，避免短 token 抢走长 token 的前缀。

注册时会检查：特殊 token 必须是非空字符串，ID 必须是大于等于 0 的整数（`bool` 不算），不能与 `0..255`、任何已学合并 ID 或其他特殊 token 冲突。否则解码时一个 ID 可能对应多个不同的字符串，信息就无法还原。

## 6. 正则预切分：让合并发生在更合理的位置

### 6.1 为什么需要预切分

如果直接在整段字节流上训练，BPE 可能把常见的空格、标点、词尾合并成跨词 token；而且合并后的序列粒度很粗，新文本里稍有上下文变化就不适用。GPT-2 引入的正则预切分先按一套固定规则把文本切成 chunk，再在每个 chunk 内部做 BPE。它带来的效果是：

- 合并不会跨越 chunk 边界，例如通常不会把某个单词的尾部和下一个单词的开头粘在一起；
- 规则对不同文本更稳定，空格、数字、标点的处理方式更加一致；
- 正则规则只依赖于文本本身，与训练语料无关，因此可以固定下来并随模型一起保存。

需要强调：正则切分是**文本级的硬边界**，BPE 是 chunk 内部的软合并。chunk 并不是“词”：它可能把前导空格和单词放在一起，也可能把标点和后面的字母放在一起。

### 6.2 GPT-4 切分正则逐段看

实现采用第三方 `regex` 库，因为标准库 `re` 不支持 `\p{L}`、`\p{N}` 这类 Unicode 属性，也不支持占有量词（possessive quantifier，如 `?+`、`++`）。默认模式是 `GPT4_SPLIT_PATTERN`：

```python
r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

按顶层分支拆开，它大致在匹配这些模式：

1. `'(?i:[sdmt]|ll|ve|re)`：英文缩写后缀，如 `'s`、`'re`、`'ll`，大小写不敏感；
2. `[^\r\n\p{L}\p{N}]?+\p{L}+`：一个可选的“非换行、非字母、非数字”字符，后接一串 Unicode 字母。常见效果是让前导空格或某个标点跟着后面的单词，如 `" world"`、`"，世界"`；
3. `\p{N}{1,3}`：每次匹配 1 到 3 个数字，长数字串被拆成小段；
4. ` ?[^\s\p{L}\p{N}]++[\r\n]*`：可选空格、一串标点类字符，再加零个或多个换行；
5. `\s*[\r\n]`：一段空白并以换行结束；
6. `\s+(?!\S)`：后面不紧跟非空白字符的空白，通常处理行尾或文本末尾的空白；
7. `\s+`：前面都没有匹配时的空白兜底。

我们不需要背诵每条正则，但要理解它是**压缩效率导向的经验规则**，不是语法分析。实机运行 `RegexTokenizer()._split(...)` 可以看到边界如何落点：

```python
RegexTokenizer()._split("Hello, world! I'm testing 1234567890.")
# ["Hello", ",", " world", "!", " I", "'m", " testing", " ", "123", "456", "789", "0", "."]

RegexTokenizer()._split("你好，世界！Hello!  ")
# ["你好", "，世界", "！Hello", "!", "  "]

RegexTokenizer()._split("we're we'll I'd it's")
# ["we", "'re", " we", "'ll", " I", "'d", " it", "'s"]
```

可以看到，`" world"`、`" testing"` 都带着前导空格；`1234567890` 被拆成三段一组；英文缩写后缀被单独切开。这些边界会在训练和编码中保持一致。

实现还导出了 `GPT2_SPLIT_PATTERN`，对应早期 GPT-2 的切分策略，适合需要复现旧词表或做对比实验时使用：

```python
r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

### 6.3 任意正则都必须保持无损

用 Python 正则做文本切分有一个陷阱：`re.findall(pattern, text)` 不保证返回文本的一个划分。如果模式没有覆盖全部字符，未匹配的部分会被直接丢掉；如果模式里带捕获组，`findall` 返回的是组内容而不是完整匹配；空匹配还会制造大量长度为 0 的 chunk。

因此，`RegexTokenizer._split` 没有直接使用 `findall`，而是保留了未匹配的间隙：

```python
chunks = []
pos = 0
for match in self.compiled_pattern.finditer(text):
    start, end = match.span()
    if start < pos:                 # 与已消费区间重叠
        continue
    if start > pos:                 # 两个匹配之间的“缝隙”也要保留
        chunks.append(text[pos:start])
    if end > start:                 # 忽略空匹配
        chunks.append(text[start:end])
    pos = max(pos, end)
if pos < len(text):
    chunks.append(text[pos:])
return chunks
```

所有 chunk 按原顺序拼接起来，必然等于输入文本。这个性质对自定义正则尤其重要：即使模式只匹配大写字母，小写片段也会原样进入后续编码流程，不会被丢掉。训练时使用的 `_training_chunks` 与编码时使用的 `encode_ordinary` 都调用同一个 `_split`，保证训练和推理的边界规则一致。

模式可以由字符串或已编译的正则对象给出。保存和加载后，基类会调用 `_after_state_change` 钩子，`RegexTokenizer` 在钩子里重新编译模式并清空缓存。这修复了一类常见问题：加载一个自定义模式的模型后，对象仍拿着初始化时的 GPT-4 默认正则，导致训练和编码行为不一致。

## 7. `tiktoken` 互操作：把 GPT-4 的词表装进同一套结构

### 7.1 从 `mergeable_ranks` 恢复合并规则

`tiktoken` 不保存 minbpe 那样的 `(p0, p1) -> idx` 表，而是提供 `mergeable_ranks`：字节串 token 到排名（rank）的映射。想把它转换成可训练的 BPE 表示，需要反向还原每条合并的两个子节点。

方法在 `recover_merges` 中实现。对每个长度大于 1 的 token，把它先拆成单个字节，再反复查找“相邻两段拼起来后仍出现在 `mergeable_ranks` 中、且排名小于当前 token 排名”的组合，选择其中排名最小的一对合并，直到最后恰好剩下两段：

```text
parts = [bytes([b]) for b in token]
while True:
    # 在所有可合并的相邻段中，找 rank 最小的那一对
    ...
    if 找不到这样的相邻对:
        break
    parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]

# 最终应满足 len(parts) == 2
merges[(rank(parts[0]), rank(parts[1]))] = rank(token)
```

“小于当前 token 排名”这个限制很关键：它确保我们恢复的是训练时**先于**该 token 出现的子合并，而不是误用后学到的规则。如果最终不能得到恰好两个部分，说明这份 `mergeable_ranks` 无法用这种二元合并结构表示，实现会抛出异常。

### 7.2 字节置换：为什么不能把字节直接当作 ID

GPT-2 家族出于历史原因，会对 0..255 的原始字节做一个可逆置换，让每个字节都映射到可打印的 Unicode 字符；到了 `tiktoken` 的 `cl100k_base`，单字节 token 的排名也不是 `0..255` 的自然顺序。如果直接把输入字节当成 ID 去套用合并规则，路径根本对不上。

`TiktokenTokenizer` 通过一个 256 项的置换表 `byte_shuffle` 处理它：

```python
self.byte_shuffle = {
    i: int(mergeable_ranks[bytes([i])]) for i in range(256)
}
```

编码一个 chunk 时，先把每个原始字节 `b` 换成 `byte_shuffle[b]`，再交给父类的 BPE 合并逻辑：

```python
def _encode_chunk(self, text_bytes):
    shuffled = bytes(self.byte_shuffle[b] for b in text_bytes)
    return super()._encode_chunk(shuffled)
```

解码时走相反方向：先正常查词表得到 token 的字节表示，再逐字节应用 `inverse_byte_shuffle`，最后统一 UTF-8 解码。保存模型时，`byte_shuffle` 和 `merges`、`pattern`、特殊 token 一起写入模型文件；加载时还会检查这 256 个值是否恰好是 `0..255` 的一个排列，防止损坏或伪造的置换表导致解码静默出错。

### 7.3 `TiktokenTokenizer` 与 `GPT4Tokenizer`

- `TiktokenTokenizer(encoding_name="cl100k_base")` 是通用封装：从 `tiktoken.get_encoding(encoding_name)` 读取模式、合并排名、单字节置换和特殊 token。它是预训练封装，`train()` 会抛出 `NotImplementedError`。
- `GPT4Tokenizer()` 固定使用 `cl100k_base`，但显式采用 `GPT4_SPLIT_PATTERN` 和 `GPT4_SPECIAL_TOKENS`（`<|endoftext|>`、`<|fim_prefix|>`、`<|fim_middle|>`、`<|fim_suffix|>`、`<|endofprompt|>`），与 minbpe 的 GPT-4 封装对齐。

在本次环境的实测中：

```python
from mxhbbpe import GPT4Tokenizer

gpt4 = GPT4Tokenizer()
ids = gpt4.encode("Hello, 世界！", allowed_special="all")
# [9906, 11, 220, 3574, 244, 98220, 6447]
assert gpt4.decode(ids) == "Hello, 世界！"

assert gpt4.encode("<|endoftext|>", allowed_special="all") == [100257]
```

这个封装依赖 `tiktoken` 的内部属性（`_pat_str`、`_mergeable_ranks`、`_special_tokens`）来读取数据，因此能工作多久取决于上游是否改变这些私有接口；在需要升级 `tiktoken` 时，应重新运行对齐测试。它将 `cl100k_base` 的合并表恢复成与 `RegexTokenizer` 相同的结构，也补齐了在 minbpe 原实现中容易遗漏的细节：GPT-4 特殊 token 的解码、模型保存与重新加载、校验字节置换的合法性。

## 8. 保存与加载：可读文本与无损 JSON

### 8.1 为什么有 `minbpe v1` 和 `mxhbbpe v1` 两种格式

一个 BPE 模型至少需要保存模式、特殊 token 和有序合并表。minbpe 的文本格式很简洁：

```text
minbpe v1
<pattern>
<特殊 token 数量>
<特殊 token> <ID>
...
<p0> <p1>
<p0> <p1>
...
```

合并 token 的 ID 从 256 开始按行号隐式递增。问题在于，它用换行分隔字段、用空白分隔特殊 token 和 ID，因此无法无损表达以下内容：

- 以换行或首尾空白开头/结尾的正则模式；
- 包含空白字符的特殊 token；

所以 `save` 会在满足兼容条件时写 `minbpe v1`：模式不含 `\n`、`\r`，且 `pattern == pattern.strip()`，所有特殊 token 都不含空白字符。这样绝大多数标准模型（包括 GPT-2/GPT-4 正则）生成的文件仍然能被原始 minbpe 读取。

不满足条件时，改用两行格式：

```text
mxhbbpe v1
{"pattern": "...", "special_tokens": [["<|endoftext|>", 100257]], "merges": [[97, 97, 256], [256, 97, 257]]}
```

第二行是完整的 JSON。`pattern`、`special_tokens` 和带显式目标 ID 的 `merges` 都保留下来，`ensure_ascii=False` 使非 ASCII 模式更可读。加载器根据第一行的版本标识选择解析分支，因此能同时读取原始 minbpe 文件和新格式文件。

`TiktokenTokenizer` 使用独立的 `mxhbbpe-tiktoken v1` JSON 格式，额外保存 `encoding_name` 与 `byte_shuffle`，以完整保留它的编码行为。

### 8.2 先校验，再修改状态

加载一个可能损坏的模型文件时，不应该当场把旧状态改到一半。`Tokenizer.load` 先在局部变量里解析版本、模式、特殊 token 和合并表，再调用 `_validate_special_tokens` 与 `_make_vocab` 完成 ID 冲突、父节点顺序和字节拼接的校验，最后才一次性写入 `self.*` 并调用 `_after_state_change`。解析和一致性校验阶段的异常会在提交前抛出，不会留下只改了一半的旧状态。

加载时还会：

- 只接受以 `.model` 结尾的路径；
- 遇到不认识的首行版本直接报错；
- 在 `RegexTokenizer` 中重新编译保存的模式，并清空编码缓存；
- 在 `TiktokenTokenizer` 中检查 `byte_shuffle` 是 0..255 的排列。

除了模型文件，`save` 还会写一个同名 `.vocab` 文件，供人阅读或调试。它按 ID 排序，单个 token 显示为 `[内容] ID`，合并得到的 token 显示为 `[父1][父2] -> [内容] ID`。`render_token` 会把控制字符显示成 `\uXXXX` 转义，并使用 UTF-8 替换解码显示不完整字节；因此 `.vocab` 是可视化辅助，**真正用于无损恢复的是 `.model`**。

## 9. 一次完整的使用示例

下面的代码覆盖训练、特殊 token、编码解码和保存加载。实际使用时，确保 `mxhbbpe` 包位于 `sys.path` 中（例如 `sys.path.insert(0, "base/mxhbbpe")`）。

```python
from mxhbbpe import RegexTokenizer

# 1. 训练（corpus 可以是长文本；这里只用一小段示意）
corpus = "aaabdaaabac"
tok = RegexTokenizer()
tok.train(corpus, vocab_size=259)

# 2. 注册特殊 token（放在训练后，ID 不要与已有 token 冲突）
tok.register_special_tokens({"<|endoftext|>": 100257})

# 3. 编码 / 解码
text = "你好，BBPE！<|endoftext|>"
ids = tok.encode(text, allowed_special="all")
assert tok.decode(ids) == text

# 4. 保存与重新加载
tok.save("demo")
tok2 = RegexTokenizer()
tok2.load("demo.model")
assert tok2.encode(text, allowed_special="all") == ids
```

在本地环境的运行结果是：

```text
ids = [228, 189, 160, 229, 165, 189, 239, 188, 140, 66, 66, 80, 69, 239, 188, 129, 100257]
tok.decode(ids) == '你好，BBPE！<|endoftext|>'
```

这段示例中，基础词表只学到了 `aa`、`aaa`、`aaab` 等少数片段，所以中文字符和大多数英文大多仍是单字节 token；最后一个是特殊的 `<|endoftext|>`，直接映射为 100257。真实语料训练出的模型会有成千上万条合并规则，才能把常见字词压缩成更短的序列。

## 10. 实现里最容易出错的十个地方

1. **让合并重叠**：三个相同字节合并后会多出一个副本；必须从左到右、每次跳过两个位置。
2. **用 `findall` 做任意正则切分**：未匹配部分会丢失，带捕获组时返回的也不是完整匹配；用 `finditer` 记录 span 并补齐间隙。
3. **把 `vocab_size` 当作一定能达到的目标**：没有相邻 pair 可合并时必须提前停止。
4. **加载模型后忘记重编正则、清空缓存**：保存的自定义模式没有生效，训练和编码边界不一致。
5. **先改状态再校验**：遇到坏文件时会让当前分词器处于半更新状态；先局部解析和验证，再提交。
6. **把特殊 token 当作普通文本或随意放行**：默认的 `allowed_special="none_raise"` 是对提示注入的第一道保护，只应该在可信上下文中显式放行。
7. **逐个 token 做 UTF-8 解码**：多字节字符被拆到多个 token 时，单个 token 会遇到非法或不完整的字节序列（严格模式报 `UnicodeDecodeError`，替换模式得到 `U+FFFD`）；先拼接字节，再统一解码。
8. **以为 token 一定对应一个字符或一个词**：BBPE 的 token 只是一段字节，边界完全由合并规则和正则决定。
9. **把 tiktoken 的字节直接当 ID**：`byte_shuffle` 没有处理的话，编码结果会和 `tiktoken` 不一致，解码也会损坏多字节文本。
10. **保存时只存 `merges`**：正则模式、特殊 token、合并顺序和字节置换都会影响结果，缺一不可。

围绕这些边界，`mxhbbpe` 还做了以下回归验证：与 minbpe 的 `RegexTokenizer` 在多组随机语料和自定义正则上做训练与编码对比，结果一致；基本分词器的合并序列与 minbpe 一致；保存后由原始 minbpe 读取，以及原始 minbpe 保存的模型由本实现读取，均通过；`TiktokenTokenizer` 在 100 余个样本上的 `encode`/`decode` 与 `tiktoken` 对齐；`GPT4Tokenizer` 的普通文本、特殊 token 和保存加载往返均通过。这些测试覆盖的是本实现的兼容性与边界行为，不代表所有可能的正则或所有 `tiktoken` 版本都自动兼容。

## 11. 结语

BBPE 的核心并不复杂：以 256 个字节为底座，用“统计最高频相邻对并合并”的贪心规则学习字节词典，再通过优先级匹配完成编码。真正让一个实现从“能跑”到“可靠”的，是大量看似琐碎的工程细节：

- 正则切分是否无损；
- 合并是否严格不重叠；
- 特殊 token 的边界和放行策略是否清楚；
- 保存文件能否完整表达自定义模式与顺序；
- 加载失败时状态是否安全；
- 多字节 UTF-8 是否在正确的位置解码；
- 与外部预训练词表（如 `tiktoken`）互操作时，排名与字节置换是否还原正确。

理解这些细节以后，Tokenizer 就不再是调包时看不到的黑盒，而是一套可以自己验证、自己扩展的字节级数据结构。若想进一步深入，可以阅读 GPT-2 论文中关于 byte-level BPE 的段落，或对照 `minbpe`、`tiktoken` 与 SentencePiece 的源码，观察它们如何在正则切分、并行预分词和大词表训练上做工程优化。

## 参考资料

- Gage, P. *A New Algorithm for Data Compression*（1994）——BPE 在数据压缩中的早期形式。
- Sennrich, R., Haddow, B., & Birch, A. *Neural Machine Translation of Rare Words with Subword Units*（2016）——BPE 被系统用于神经机器翻译的 subword 表示。
- Radford, A. et al. *Language Models are Unsupervised Multitask Learners*（2019）——GPT-2 使用 byte-level BPE 与正则预切分。
- Wang, C., Cho, K., & Gu, J. *Neural Machine Translation with Byte-Level Subwords*（AAAI 2020）—— Byte-level BPE 在多语言翻译中的代表性工作。
- Karpathy, A. [minbpe](https://github.com/karpathy/minbpe) —— 本文实现的模块结构参考。
- OpenAI [tiktoken](https://github.com/openai/tiktoken) —— `cl100k_base` 等预训练编码的原始实现。
