# Qwen3.5-0.8B 实验文本

语料保持原文顺序，编码时不插入聊天模板、特殊标记或填充。长度以原始 token ID 数计。各组可直接读取一个连续片段，无须重复拼接。

| 类别 | 内容与顺序 | 总 token 数 |
|---|---|---:|
| zh | 曹雪芹《紅樓夢》繁体正文，从第一回开始 | 100563 |
| en | CPython v3.12.4 英文手册源文档，依次为 stdtypes、functions、os、pathlib、asyncio-task | 153794 |
| code | CPython v3.12.4 C 源码，依次为 listobject、dictobject、setobject、tupleobject、abstract、longobject | 196103 |

## 来源与许可

中文文本采用 [电子书 24264](https://www.gutenberg.org/ebooks/24264)，录入者 Wei-yi Kao。目录将该作品列为美国公有领域。按[来源站的复用说明](https://www.gutenberg.org/policy/license.html)取正文节选，去除平台页眉、页脚和标识，以正文前 120000 个 Unicode 字符内最后一个完整行结束。使用 UTF-8，统一换行符为 LF。

英文和 C 源码分别取自 [CPython 手册](https://github.com/python/cpython/tree/v3.12.4/Doc/library) 和 [CPython Objects](https://github.com/python/cpython/tree/v3.12.4/Objects)。保留各文件原文，统一换行符为 LF，文件之间加入两个 LF，生成对应的 token 序列。脚本会将 [PSF 许可](https://github.com/python/cpython/blob/v3.12.4/LICENSE) 保存到 LICENSE-CPython.txt。

Copyright (c) 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010,
2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023 Python Software Foundation;
All Rights Reserved

## 读取与复核

在 qwen 目录运行以下代码，读取时会核验文件 SHA-256。每个 u32 文件都是连续的小端无符号 32 位整数。切分在编码后进行，末尾可能落在一个多字节字符的途中。请直接将 token ID 传给模型。

```python
from corpus import get_ids, get_text, KINDS
for kind in KINDS:
    ids = get_ids(kind, 65536, offset=0)
    text = get_text(kind)
    assert len(ids) == 65536
```

完整来源 URL、输入和输出的 SHA-256、分词器版本与哈希均记录在 [manifest.json](manifest.json)。首次运行时先准备 [模型分词器及配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，再从 qwen 目录执行以下命令。脚本会核对已有清单，检查两种编码路径一致、完整解码可还原原文且序列内没有特殊标记。重建只需要 CPU。

```powershell
python corpus/build.py --model model/Qwen3.5-0.8B
```
