# rag-task-service RAG 持久化向量库接入方案

## Context

`work/rust/rag-task-service` 当前 RAG 链路是玩具级：[rag.rs](file:///your/workspace/work/rust/rag-task-service/src/rag.rs) 用 `DefaultHasher` 对 bigram 哈希到 384 维做伪 embedding；[store.rs](file:///your/workspace/work/rust/rag-task-service/src/store.rs) 把 `chunks: Vec<DocumentChunk>` 全放在内存 `TaskStore` 里，`search()` 线性扫描余弦相似度，进程重启即丢失。

目标：在保持现有 demo/测试离线可跑的前提下，**可切换地**接入持久化向量数据库与真实语义 embedding，使 RAG 链路具备生产形态。

已确认的三项选型（用户决策）：
1. **向量库**：LanceDB 嵌入式（持久化到本地 Lance 文件，无外部服务）
2. **存储抽象**：`VectorStore` trait，内存实现为默认后端，env 切换 LanceDB
3. **Embedding**：`Embedder` trait，hash 实现为默认（离线/测试），env 切换本地 Ollama（OpenAI 兼容 `/v1/embeddings`）

## 架构

### 两个可插拔 trait（`#[async_trait]`，`Arc<dyn Trait>` 派发）

`Embedder`（新 `src/embedding.rs`）：
```rust
#[async_trait]
pub(crate) trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, BackendError>;
}
```
- `HashEmbedder`：搬入现有 `embed()`+`normalize()` 逻辑，384 维。**修正**：`normalize` 后若 norm==0（全零向量，LanceDB cosine 会拒绝），置某一维为 1.0。
- `OllamaEmbedder`：`reqwest::Client`（30s 超时）POST `{EMBEDDING_API_BASE}/embeddings`，body `{"model","input":[...]}`，解析 `data[*].embedding`。批量单请求，batch ≤ 64。`Authorization: Bearer {key}` 仅当 `EMBEDDING_API_KEY` 非空。**`dim()` 探测**：构造时 embed 一个探针 token（如 `"x"`）读 `.len()`，不硬编码。

`VectorStore`（新 `src/vector_store.rs`）：
```rust
pub(crate) struct ChunkRecord { document_id: u64, chunk_index: usize, text: String, vector: Vec<f32> }
pub(crate) struct ChunkMatch { document_id: u64, chunk_index: usize, text: String, score: f32 } // score = 相似度

#[async_trait]
pub(crate) trait VectorStore: Send + Sync {
    async fn upsert(&self, records: Vec<ChunkRecord>) -> Result<(), BackendError>;
    async fn remove_document(&self, document_id: u64) -> Result<(), BackendError>;
    async fn search(&self, query: &[f32], limit: usize) -> Result<Vec<ChunkMatch>, BackendError>;
    async fn clear(&self) -> Result<(), BackendError>;
}
```
- `InMemoryVectorStore`：`RwLock<Vec<DocumentChunk>>`，搬入现有 `retain`+`extend`+余弦扫描逻辑。`score` 直接是 cosine 相似度。
- `LanceDbVectorStore`：见下节。

### AppState 与锁无关化重构

`AppState`（[store.rs](file:///your/workspace/work/rust/rag-task-service/src/store.rs)）新增字段：
```rust
pub struct AppState {
    pub(crate) store: Arc<RwLock<TaskStore>>,
    embedder: Arc<dyn Embedder>,
    vector_store: Arc<dyn VectorStore>,
    import_tx: mpsc::Sender<ImportJob>,
}
```
`AppState::new(config: Config)` 取代无参 `new()`（[main.rs](file:///your/workspace/work/rust/rag-task-service/src/main.rs) 调用处同步改）。`Config` 决定构造哪个 embedder/vector_store。

**关键：网络/磁盘 I/O 不持 TaskStore 锁。** `process_import` 重排为：
1. `store.write().await.begin_import(job)` → 标记 Processing、task 5%，返回 content（短暂锁）
2. `chunk_text(&content)`（无锁）
3. `store.write().await.update_import_progress(25, "已切分 N 块")`（短暂锁）
4. `embedder.embed(&texts).await`（无锁，网络）
5. `store.write().await.update_import_progress(60, "向量化中")`（短暂锁）
6. `vector_store.remove_document(id).await` + `vector_store.upsert(records).await`（无 TaskStore 锁）
7. `store.write().await.complete_import(job, chunk_count)` → 标记 Ready、task 100%（短暂锁）
8. 任一步失败 → `store.write().await.fail_import(job, err)`（短暂锁）

`import_worker(store, embedder, vector_store, receiver)` 签名同步增加两个参数。

`search` 编排移到 `AppState::search(query)`：`embedder.embed(&[q])` → `vector_store.search(vec, limit)` → `store.read().await.enrich_search(matches)`（短暂读锁，查 `documents` 拿 `document_name`）。`TaskStore` 丢弃 `chunks` 字段与 `search` 方法，新增 `enrich_search`。`SearchResult.chunk_index` 保持 `usize`（u64→usize 映射在 enrich 内做，public schema 不变）。

### LanceDB 实现要点（`LanceDbVectorStore`）

依赖：`lancedb = "0.33"`（需 Rust ≥1.91；若工具链不足 pin `=0.23.1`，API 几乎一致）+ `futures`（`try_collect`）+ `arrow-array`/`arrow-schema`/`arrow`（**pin 到 `cargo tree -i arrow-schema` 解析出的版本**，避免版本错配）。

- **连接**：`lancedb::connect(&path).execute().await?`
- **表名按维度**：`format!("chunks_d{}", embedder.dim())`，启动时 open。解决切换 embedder（384→768）维度不匹配的静默失败。
- **open-or-create**（`CreateTableMode::NoOverride` 不存在）：先 `db.open_table(name).execute().await`，匹配 `Err(lancedb::Error::TableNotFound)` 时 `db.create_empty_table(name, schema).execute().await`。
- **schema**：`document_id UInt64`、`chunk_index UInt64`、`text Utf8`、`vector FixedSizeList<Float32>(dim)`。
- **upsert**：先 `table.delete("document_id = {id}")`（SQL `&str` 谓词，每个 doc 一次），再 build `RecordBatch`（`UInt64Array`/`StringArray`/`FixedSizeListArray::from_iter_primitive::<Float32Type,_>`）经 `RecordBatchReader + Send` 调 `table.add(reader).execute()`。
- **search**：`table.query().nearest_to(&query)?.distance_type(DistanceType::Cosine).limit(n).execute().await?` → `try_collect::<Vec<RecordBatch>>()`。读自动追加的 `_distance` 列，**`score = 1.0 - distance`** 转回相似度。默认 brute-force（<50k 行无需建索引）。
- **clear**：`db.drop_table(name)`。
- **构建陷阱**：`lzma-sys`（lancedb 间接依赖）在精简镜像可能缺 liblzma → README 注明 `brew install xz` 或加 `lzma-sys = { features = ["static"] }`。

### Config（新 `src/config.rs`）

集中解析 env：`PORT`(3000)、`VECTOR_STORE`(in_memory|lancedb)、`LANCEDB_PATH`(./data/lancedb)、`EMBEDDING_API_BASE`(空=hash)、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`(nomic-embed-text)。`main.rs` 改为 `let cfg = Config::from_env(); router(AppState::new(cfg))`。

### 错误处理

新增 `BackendError`（`thiserror` 或手写 enum，含 `Embed`/`VectorStore`/`Ollama` 变体，impl `Display`）。`ApiError` 新增 `ServiceUnavailable(503)` 变体专门承载 Ollama 连接失败（区别于 500 内部错误），其余 backend 错误 → `ApiError::internal`。

## 文件改动清单

| 文件 | 改动 |
|---|---|
| `Cargo.toml` | 加 `reqwest`(json,rustls-tls,no-default)、`async-trait`、`lancedb`、`futures`、`arrow`/`arrow-array`/`arrow-schema`(pin)、`thiserror`、可选 `lzma-sys`(static) |
| `src/config.rs` (新) | `Config::from_env()` |
| `src/embedding.rs` (新) | `Embedder` trait + `HashEmbedder` + `OllamaEmbedder`（搬入 rag.rs 的 embed/normalize，加全零保护 + dim 探测） |
| `src/vector_store.rs` (新) | `VectorStore` trait + `InMemoryVectorStore` + `LanceDbVectorStore` |
| `src/store.rs` | `AppState` 加 embedder/vector_store 字段；删 `chunks` 字段、`search`、`complete_import` 的存块逻辑；加 `enrich_search`；`process_import`/`import_worker` 重排锁无关化；`AppState::new(Config)`；更新两个单测 |
| `src/rag.rs` | 保留 `chunk_text`/`cosine_similarity`（re-export 给 vector_store 用）；`embed`/`normalize` 移到 `HashEmbedder`；`chunks_and_embeds_text` 测试随之迁移 |
| `src/api.rs` | `search` handler 改调 `AppState::search`；`upload_document` 不变 |
| `src/error.rs` | 加 `ServiceUnavailable` 变体 + 503；`BackendError` → `ApiError` 转换 |
| `src/lib.rs` | 声明 `config`/`embedding`/`vector_store` 模块 |
| `src/main.rs` | `Config::from_env()` → `AppState::new(cfg)` |
| `frontend/src/App.jsx` | 加 RAG 面板：上传(.txt/.md/.markdown)、文档列表(状态/chunk数，processing 时轮询)、搜索框+结果(文档名/chunk/文本/score) |
| `frontend/src/styles.css` | 复用 `.panel`/`.badge` 等，加 `.rag-panel`/`.doc-item`/`.search-result` 少量样式 |
| `Makefile` | 加 `rag-smoke`（需 Ollama+Lancedb，env 未设则 skip）；不并入 `verify` |
| `README.md` | 文档化新 env、LanceDB/Ollama 启动、新 UI、构建依赖(xz) |
| `.gitignore` | 加 `/data`（LanceDB 持久化目录） |

## 前端 RAG 面板（App.jsx）

新增一个 `<section className="panel rag-panel">`，与现有看板同页：
- 上传：`<input type="file" accept=".txt,.md,.markdown">` → `POST /api/documents`（multipart），上传后触发 `refreshDocuments()`
- 文档列表：`GET /api/documents`，每条显示 name + 状态 badge（queued/processing/ready/failed）+ chunk_count + error；当任一 doc 处于 queued/processing 时启动 2s 轮询 `setInterval`，全部稳定后停止
- 搜索：`<input>` + 回车/按钮 → `GET /api/search?q=...`，结果列表展示 `document_name`、`chunk_index`、`text`（截断）、`score`（百分比）
- 复用现有 `request()` helper、`.panel`/`.badge`/`.empty`/`.error` 样式

## 验证

1. **离线全检**（hash embedder + in-memory，无需 Ollama/Docker）：
   ```bash
   cd work/rust/rag-task-service
   make verify        # fmt-check + check + test + clippy
   make api-smoke     # 任务 CRUD 流程仍通过
   ```
   预期：现有 `stale_updates...`、`indexes_document...`（改写后）+ 新增 `InMemoryVectorStore`/`LanceDbVectorStore`(temp dir) 单测全绿。
2. **LanceDB 持久化**（无需 Ollama）：
   ```bash
   VECTOR_STORE=lancedb make run &
   # 上传文档、搜索、Ctrl+C 重启后再搜索，确认数据持久
   ```
3. **Ollama 真实 embedding**（需先 `ollama pull nomic-embed-text && ollama serve`）：
   ```bash
   EMBEDDING_API_BASE=http://127.0.0.1:11434/v1 EMBEDDING_MODEL=nomic-embed-text \
   VECTOR_STORE=lancedb make rag-smoke
   ```
   `rag-smoke` 上传样例 .md → 轮询至 ready → `GET /api/search?q=rust` 断言返回含关键词的结果。
4. **前端联调**：`make dev`，访问 5173，验证上传→看板任务进度推进→文档列表转 ready→搜索返回带 score 结果。
5. **构建依赖**：首次 `cargo build` 若 `lzma-sys` 报错，按 README 装 `xz`。

## 不在本次范围

- 不建 IVF_PQ 向量索引（<50k 行 brute-force 足够）
- 不做并发导入（保持单 worker 串行）
- 不持久化 tasks/documents/events（仅向量持久化；TaskStore 仍内存）
- 不接多个 embedding provider（仅 Ollama，但 OpenAI 兼容协议天然兼容其他）
