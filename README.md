# atg-bridge v2 — ACP 版 OpenAI 兼容桥

把本机已登录的 Antigravity CLI（`agy`）以 **ACP 协议** 驱动，对外暴露 OpenAI 兼容的
`/v1/chat/completions`，并支持**完整的 function calling 往返**。

v1（`..\bridge.py`，端口 8787）走 headless `agy -p`，单次一问一答、**不能传工具**。
v2 换个思路：`agy acp` 起来后，由**客户端**在 `session/new` 里注入一个 MCP 服务器，
模型就把注入的工具当原生工具调用，参数原样回来。

```
DeepTutor / 任意 OpenAI 客户端
        │  POST /v1/chat/completions  (tools=[...])
        ▼
   bridge2.py  ──spawn──►  agy acp  ──spawn──►  mcp_stub.py   (每会话一个)
        ▲                    │                       │
        │  session/update    │  tools/call           │ 记录到 tool_calls.jsonl
        └── tool_calls ◄─────┘ ◄─── 哨兵文本 ────────┘   （真结果由调用方下一条给）
```

## 文件

| 文件 | 作用 |
| --- | --- |
| `mcp_stub.py` | 被 `agy` 拉起的 stdio MCP 服务器。把请求里的 OpenAI tools 转成 MCP `{name, description, inputSchema}`；每次 `tools/call` 追加一行 JSON 到 `tool_calls.jsonl`，然后回固定哨兵文本让模型**结束本轮**。纯标准库。 |
| `bridge2.py` | HTTP 桥本体（端口 **8790**）：`GET /v1/models`、`POST /v1/chat/completions`（流式/非流式、tools/续轮）、单活跃 ACP 会话管理、帧循环、日志。纯标准库。 |
| `test_e2e.py` | 端到端验收：无工具聊天 → 工具调用 + 续轮（非流式）→ 同样两条腿的流式版 → **增量投递 → 字节墙回归（全量/增量）→ 验证墙单元模拟**。需要 venv 里的 `openai` SDK。 |
| `README.md` | 本文件。 |

运行期产物（按任务约定在 v2 目录之外，可用环境变量改位置）：

* `$env:ATG_SESSIONS_DIR`（默认 `<仓库>\sessions`）下每会话一个 `s<N>\` 目录
  * `tools.json` — 该会话请求带来的 OpenAI tools（`mcp_stub` 读它）
  * `tool_calls.jsonl` — 模型真实触发的每次 `tools/call`（权威参数来源）
  * `mcp.log` — MCP 侧收发流水
* `$env:DT_LOG_DIR`（默认 `<仓库>\logs`）下的 `atg-bridge2.log` — 桥的日志（沿用 v1 的 `log()` 风格）

## 起

```powershell
# 任何 Python 都行（bridge2 只用标准库），前台调试推荐 -u
python -u bridge2.py

# 或者自定义端口
$env:ATG_BRIDGE_PORT = "8787"; python -u bridge2.py
```

启动日志里会出现 `bridge2 listening on 127.0.0.1:8790 agy=... python=... stub=...`。
`python=` 是给 MCP 子进程用的解释器：优先 `$env:DT_PYTHON`，否则当前解释器
（跳过 `pythonw.exe`，它没有可用 stdout）。

自检：

```powershell
curl.exe http://127.0.0.1:8790/v1/models
curl.exe http://127.0.0.1:8790/health
```

## 停

* 前台跑：`Ctrl+C`（会顺手 `session/close` + terminate 掉 agy 子进程）。
* 后台跑的：`Stop-Process -Id <pid>`；`agy.exe` 子进程会随 stdin 关闭自行退出。
  真挂了的话：`Get-Process agy | Stop-Process`（注意别误杀 8787 那个 v1 桥，它也是 python）。

端口只占 8790，**不动 8787**，也不读写 v1 的任何文件。

## 用（OpenAI SDK）

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8790/v1", api_key="local-agy", timeout=420)

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询城市实时天气",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]

msgs = [{"role": "user", "content": "北京今天天气怎么样？"}]
r = c.chat.completions.create(model="gemini-4-neon-low", messages=msgs, tools=tools)
call = r.choices[0].message.tool_calls[0]          # id="call_1", name="get_weather"

msgs += [
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": call.id, "type": "function",
                     "function": {"name": call.function.name,
                                  "arguments": call.function.arguments}}]},
    {"role": "tool", "tool_call_id": call.id, "name": "get_weather",
     "content": "晴，25 度"},
]
r2 = c.chat.completions.create(model="gemini-4-neon-low", messages=msgs, tools=tools)
print(r2.choices[0].message.content)
```

要点：

* 只要 `messages` **最后一条是 `role:"tool"`**，就是**续轮**（必须复用同一个桥进程里还活着的会话），
  否则按**新会话**处理（会关掉旧 agy 进程）。
* 续轮会把这批 `tool` 消息渲染成 `【工具结果：<name>】\n<content>`；`content` 可以是字符串，
  也可以是 `[{"type":"text","text":...}]`。
* 有工具调用 → `finish_reason="tool_calls"`，`id` 形如 `call_1`（`[a-zA-Z0-9_-]`）；
  没有 → `finish_reason="stop"`。`usage` 全 0（ACP 的 `usage_update` 只有 used/size，没有 token 数）。
* 没活跃会话时发续轮 → HTTP **400**；握手/回合失败 → HTTP **502** 并杀掉 agy 进程。

## 图片（视觉）通道

OpenAI 消息里 `content` 数组中的 `image_url`（`data:` URL）**会真的送到模型**，不再被丢掉。最小用法：

```python
c.chat.completions.create(model=..., messages=[{"role": "user", "content": [
    {"type": "text", "text": "这张图是什么颜色？只答颜色名。"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}},
]}])
# -> "绿色"
```

实测结论（`probes/acp_probe4.py`，PNG 用 struct+zlib 手搓，无 PIL 依赖）：

1. 被接受的 image part 就是 ACP v1 的**参考形态，一字不差**：
   `{"type": "image", "data": "<base64>", "mimeType": "image/png"}`。
   绿图答「绿色」、同形态红图答「红色」——颜色随图变，说明字节真的进了模型。
   `mime_type` / `base64` / `source.base64` 等变体都会被拒，**别自己发挥**。
2. 能力字段位置在 **`agentCapabilities.promptCapabilities`**（顶层没有）：
   `{"image": true, "audio": false, "embeddedContext": true}`。
3. **图片字节不计入 agy 的 ~170KB 文本墙**：50KB 文本 + 390KB base64 整条过去，尾部标记照常复述、
   无 `<truncated`；对照组 283KB 纯文本当场被截。所以字节守卫的预算**只算文本**；
   `IMAGES_COUNT_TOWARD_BYTE_WALL` 是"图片也计入"的预留开关（打开后图随消息一起丢，保最新）。

投递规则：

* **只支持 `data:` URL**；`http(s)://` 图片**不抓取**，压平文本里插 `[图片未转发：远程 URL]`。
* prompt 数组 **text 在前、图在后**；压平文本里图片位置留 `[图片]` 占位（纯图消息也渲染成 block）。
* `MAX_IMAGES_PER_REQUEST = 4`：超出的只带前 4 张 + `[还有 N 张图片超限未转发]`。
* `MAX_IMAGE_BYTES = 4_000_000`（按 base64 串长度）：超大的丢弃 + `[图片过大未转发：X MB]`。
* 全量/增量/续轮三条路径共用同一套解析；续轮通常没有图，解析对它是安全 no-op。
* 日志：每次投递一行 `s<N> images: N parts, M bytes`；增量摘要天然兼容图片（哈希整个 content）。

## 流式心跳（长回答不再被调用方掐死）

流式仍然是"整轮缓冲后回放"（为了让验证墙/截断能返回真 HTTP 错误），但多了保活机制：

* 前 **55 秒静默**——快速失败（验证墙实测 ~5 秒出结果）仍然拿到干净的 502；
* 超过 55 秒的**长生成**：提前提交 SSE 头 + role 分块，然后**每 20 秒发一个空 delta 分块**。
  调用方的分块空闲超时（DeepTutor 的 OpenAI 消费端实测 90 秒）只认"收到分块"，
  空 delta 对任何 OpenAI 解析器都是零污染的续命信号——不再出现"90 秒没动静 → 放弃 → 重发"的
  三重烧配额惨案（实测 2426 字答案全程心跳无中断）。
* 已提交后发现错误：无法再改状态码，记日志并直接断流（SDK 侧表现为传输错误，而不是误导性回答）。

## 协议事实（照抄实测转录，别自己发挥）

1. `agy` 启动命令 `agy acp`；stdin/stdout 换行分隔 JSON-RPC；stderr 并进 stdout，会有非 JSON 行（跳过）。
2. 握手 `initialize {protocolVersion:1, clientCapabilities:{}}`。
3. `session/new {cwd, mcpServers:[{command,args,env,cwd}], modelId}` → `sessionId` + 20 个模型。
4. `session/prompt {sessionId, prompt:[{type:"text",text}]}`；回合以该请求的 **response** 结束，
   `result.stopReason` 为 `end_turn` 算成功，`refused`/`cancelled` 算失败。
5. update 分类：`agent_message_chunk`（`content.text`）、`tool_call` / `tool_call_update`
   （`toolCallId`、`name="mcp__<tool>"`、`args`）、`usage_update` / `session_info_update` 等忽略。
6. MCP 侧：`server/discover` → `{}`，`initialize` → 2025-06-18 握手，`tools/list`，`tools/call`。
7. 注入的工具**不弹权限请求**；即便万一来了 `session/request_permission`，桥会挑
   `allow_once/allow_always` 选项自动放行，不会挂住。

## 踩过的坑（已写进代码）

* SSE 每行必须 `data: ` 开头，否则 OpenAI SDK 的 SSE 解码器直接丢帧。
* HTTP/1.1 流式必须**手写 chunked 分帧**（`hex\r\n payload \r\n`，收尾 `0\r\n\r\n`）+
  `Connection: close`，否则 httpx/h11 一帧都不给。
* 流式只发 `content` delta，不再额外发全文（会重复）。
* `agy` 在**旧会话上发新 prompt 时会把上一轮的 `tool_call` update 重放一遍**——按
  `toolCallId` 做**会话级去重**，不然续轮会凭空多出一个工具调用、把调用方带进死循环。
* `tool_calls.jsonl` 每会话只追加不清空，所以要记 `calls_consumed` 游标，只取本轮新增的行。
* `tool_call.args` 里会混进 `toolSummary`（agy 自己的展示字段），要剔除才是真的工具入参。

## 增量投递 / 字节墙 / 验证墙（2026-12-04）

三条实测事实（都写进了 `bridge2.py` 的注释）：

1. **agy 对单条 `session/prompt` 有约 170KB（UTF-8 字节）硬上限**。超限时它把 prompt 尾部
   截掉并插入字面标记 `<truncated N bytes>`，模型于是回答"你的消息被截断了"。
   实测阶梯：40k 字符 OK；80k / 120k / 145k / 160k 字符全部截断（CJK 填充 ~2.6 字节/字符）。
2. **账号需要验证时 agy 不会报错**，而是让模型回复含 `Verification Required` 的文本
   （如 "⚠ Verification Required"）。旧行为把它当正常回答流回客户端，于是"账号被验证墙拦了"
   被渲染成"你的消息被截断了"。
3. **DeepTutor 每轮发全量消息列表**，并且有自己的窗口裁剪——前后两次请求的消息数可能不变
   （旧的从头部被裁掉），所以"前缀完全一致"永远不成立，只能做**尾部块匹配**。

对应实现：

* **A. 增量投递**（治本）。每个 ACP 会话维护 `delivered`：已进入该会话上下文的消息摘要
  `(role, sha1(json(content))[:12])`。非续轮请求先拿 `delivered` 最后至多 6 条，去新请求的
  messages 里找它们作为**连续块**出现的位置（块可能因为头部裁剪而整体前移，任何位置都接受，
  取**最后一个**命中 = 最小 delta）。命中 → 不建新会话，只把块之后的新增消息压平成
  `[用户]/[助手]` 标签的 prompt 发出去（`role:"tool"` 排除，那条走续轮路径；assistant 文本保留）。
  日志：命中 `s<N> incremental delta=K msgs base=L prompt_bytes=…`，未命中
  `s<N> no-prefix-match -> full reflatten`。
* **B. 字节守卫**（兜底）。走全量压平时，若 `len(prompt.encode('utf-8')) > 100_000`：
  保留 system 消息内容 + 最近的若干条（预算 ~90KB），中间被丢掉的替换为一行
  `（中间部分历史已省略：此前 N 条消息）`，**最后一条 user 消息永远完整保留**。
  日志：`s<N> prompt compressed: X bytes -> Y bytes (dropped N msgs)`。
  压完仍 >170KB（说明新消息本身就超限）→ 直接 502，不再让用户看"被截断"。
  * **system 提示词改写会被发现**：命中的块会把 system 消息一起"藏"进历史里，所以增量路径
    额外比对请求里的 system 摘要与会话当前 system 摘要；不一致就把新的 system 块**重新投递**
    在 delta 前面（日志 `s<N> system prompt changed -> re-delivering it with the delta`），
    避免模型拿着过期的规则回答。
* **C. 明确报错**。回合结束后检查最终文本：含 `Verification Required`（不区分大小写）→
  HTTP **502** `{"error":{"message":"Antigravity account verification required - open the agy
  CLI and complete the verification in the browser","type":"agy_verification_required"}}`；
  含 `<truncated` → HTTP **502** `type=agy_prompt_too_large`（`prompt exceeded agy byte cap`）。

### 什么时候会退回全量路径（块找不到）

增量不命中就退回"新会话 + 全量压平（+ B 的守卫）"，以下任一条件成立即退回：

1. `delivered` 为空（首个请求、会话刚重建）；
2. `delivered` 的最后 6……1 条摘要在新 messages 里**都不构成连续块**——典型的：客户端换了
   会话/清空了历史、DeepTutor 把最后几轮一起裁掉、客户端改写了历史（比如编辑了上一条消息、
   换了 system prompt）、消息内容被重新序列化过（`content` 从字符串变成 `[{type:text,text}]`）；
3. 块匹配上了但**块后面没有新增消息**（纯粹的重复请求）；
4. 新增部分本身压平后仍 > 100KB（增量也要过守卫）；
5. 模型变了或工具集合变了（会话是按旧的 model/tools 建的，只能重建）；
6. 当前没有活着的会话（上次失败被 dispose 了）。

### 流式为验证检测付出的代价

流式路径改成**先整轮缓冲、再一次性发 SSE**：因为在 SSE 头写出去之后就没法再把状态码改成
502 了，而"验证墙"/"截断标记"必须是一个真的 HTTP 错误。收益是正确性（客户端拿到 502 而不是
一段像模像样的假回答）；代价是**流式退化成"回合结束后一次性吐出所有 delta"**，不再逐字出现，
首字延迟 ≈ 整轮耗时。不命中错误时 delta 的顺序和内容与逐字流完全一致。

## 已知限制

* **一次只有一个活跃会话**（ACP 本身是单子进程模型）。并发/多会话场景下，新请求会关掉旧会话，
  旧会话上未完成的续轮会拿到 400。
* 模型偶尔会先输出一句「正在调用工具…」再调工具：这种文本会随 `tool_calls` 一起返回
  （`content` 不为 None），调用方自己决定要不要显示。
* 续轮里如果模型用**完全相同的参数**再调一次同一个工具，桥会把它当新调用如实返回；
  目前只做「跨轮次重放」的去重，不做「同参数重复调用」的拦截。
* 超时：握手 30s、单轮 420s。模型思考慢（尤其 high/xhigh）时长轮靠流式心跳保活（见下）。
* 图片通道只做 `data:` URL → ACP image part 这一段：远程 URL 不抓取；最多 4 张 / 单张 4MB；
  audio 未实现；embeddedContext 仍未使用——只发 text 和 image 两种 part。
* `mcp_stub` 只回哨兵文本、**不执行**任何东西——执行永远在调用方（DeepTutor）。
* 增量投递依赖客户端"历史只追加不改写"。客户端一旦改写历史（编辑/回滚上一条消息、换 system
  prompt、把 content 从字符串改成数组），摘要就对不上，直接退回全量 + 压缩路径——正确但更贵
  （一次全量请求 + 重建会话）。见上文"什么时候会退回全量路径"。
* 压缩后的 prompt 会**丢掉中间那段历史**：模型知道被丢了（有一行标记），但它确实看不到那些
  内容。想避免这件事，就靠增量路径，别让会话一路长到 150k 字符。

## 测试

```powershell
# 任何装有 openai SDK 的 Python 都行；测试桥需已在监听（默认 8790）
python -u test_e2e.py
# 可选：BRIDGE_BASE / E2E_MODEL / E2E_TIMEOUT / E2E_LOG 环境变量覆盖默认值
```

七步：①无工具聊天 ②工具往返 ③流式工具往返 ④增量投递（三问，第 2、3 问必须走
`incremental`，且分别答"小明""小红"）⑤字节墙全量（~150k 字符历史 → 日志出现
`prompt compressed`，模型仍复述出 `MARKER-TAIL-9Q7`，答案里不许出现 `截断`/`<truncated`）
⑥字节墙增量（同一份历史，第二问走 `incremental` 并复述成功）⑦验证墙/截断的单元级模拟
（直接喂假回合文本给分类器，并证明流式路径在出结论前**没有写 SSE 头**）。

`E2E_LOG` 默认按 `E2E_LOG → DT_LOG_DIR → <本仓库>/logs` 的顺序找
`atg-bridge2.log`；断言用的是"请求前后的日志增量"，所以和生产桥共用一个日志文件也不会误判。

## Disclaimer & compliance

This is an unofficial, personal-use community tool. It is not affiliated with or endorsed by Google.

Google's updated Antigravity terms of service (2026-12-01, following the account-ban controversy) explicitly allow calling the unmodified Antigravity harness from third-party interfaces, and their developer advocate summarized the rules for using Antigravity from other tools as:

> - Should not modify the harness or binary
> - Only use ACP or headless CLI -p method
> - Cannot use internal APIs
> - Do not pool quota across accounts

This bridge follows exactly that: it spawns the unmodified `agy acp` binary, speaks only ACP v1 (JSON-RPC) plus the documented `mcpServers` session parameter, never touches or extracts OAuth credentials, and binds to loopback for a single user. Do **not** use it to serve other people or resell access. If you want Google's own words: <https://antigravity.google/terms>.

## License

MIT — see [LICENSE](LICENSE).
