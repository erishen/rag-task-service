# 混合检索（BM25 + 向量 RRF）与 LLM 重排 实施方案

## Context

当前 RAG 检索是**纯向量单通道**：`AppState::search`（store.rs:90-107）只做 embed → `vector_store.search`（cosine）→ enrich。已确认两个短板：
1. 无 BM25/关键词通道——精确词、专名、罕见词召回弱（grep `bm25|keyword|fts|tantivy` 全无匹配）。
2. 无 rerank——双塔 bi-encoder 精度有限，top-k 顺序未经交叉验证。

用户要求实现**混合搜索 + 重排**。已确认决策：
- BM25 后端：**内存 BM25 + jieba-rs 中文分词**（新建 `KeywordIndex` trait，平行于 `VectorStore`）。不采用 LanceDB 原生 FTS（0.33 的中文分词走 `tokenizer-ln` feature + inverted index，版本路由不确定，风险高）。
- 融合：**RRF（k=60）**，在 `search()` 编排层做，后端无关。
- 重排：**LLM listwise rerank，本地 Ollama `llama3.1:8b`**（`/chat/completions`）。默认关闭，`rerank=true` 或 `RERANK_MODEL` env 开启。
- 默认模式：**hybrid 为默认**，`mode=vector|hybrid` 可覆盖。

**关键约束**：前端 `App.jsx:414` 按 `Math.round(score*100)%` 渲染，假定 `score ∈ [0,1]`。RRF 原始分（双路 k=60 最高 `2/61≈0.033`）必须重缩放到 [0,1]。

## 依赖

`Cargo.toml` 追加：
```toml
jieba-rs = "0.8"   # default-dict 内嵌词典，OnceLock 缓存单例
```
不引入 BM25 crate（标准 Okapi BM25 手写 ~60 行，贴合 trait）。`ChunkRecord` 增加 `#[derive(Clone)]`。

## 文件改动

### 1. 新建 `src/chunk.rs`（共享类型迁移）
把 `ChunkRecord`/`ChunkMatch` 从 `vector_store.rs:20-34` 迁出（避免 `keyword_index` 反向依赖 `vector_store`）。`pub(crate)`，`ChunkRecord` 加 `Clone`。`vector_store.rs`/`store.rs` 改 import。`lib.rs` 注册 `mod chunk;`。

### 2. 新建 `src/keyword_index.rs`
镜像 `VectorStore` 形状的 trait + 内存 BM25 实现：
```rust
#[async_trait]
pub(crate) trait KeywordIndex: Send + Sync {
    async fn upsert(&self, records: Vec<ChunkRecord>) -> Result<(), BackendError>;
    async fn remove_document(&self, document_id: u64) -> Result<(), BackendError>;
    async fn search(&self, query_text: &str, limit: usize) -> Result<Vec<ChunkMatch>, BackendError>;
}
```
`InMemoryBm25Index`：`RwLock<Bm25State>`，状态含 `postings: BTreeMap<(u64,usize), HashMap<String,u32>>`、`doc_lengths`、`df: HashMap<String,u32>`、`total_chunks`、`total_tokens`、`texts`。常量 `K1=1.2, B=0.75`。
- 分词：`OnceLock<Jieba>` 缓存，`jieba.cut(text, false)` 精确模式，lowercase。
- `upsert` 语义对齐 `InMemoryVectorStore::upsert`（先按 document_id 移除旧 chunk 并修正 df，再插入）。
- `search`：BM25 = `Σ idf * (tf*(K1+1))/(tf + K1*(1-B+B*dl/avgdl))`，`idf = ln(1 + (N-n+0.5)/(n+0.5))`（加 1 平滑防负）。仅保留 tf>0 的 chunk，降序截 limit，回填 text。
- 单测：相关 chunk 排前、中文分词命中、upsert 覆盖旧 chunk。

### 3. 新建 `src/fusion.rs`
```rust
pub(crate) fn rrf_fuse(
    vector_matches: Vec<ChunkMatch>, keyword_matches: Vec<ChunkMatch>,
    limit: usize, k: u32,
) -> Vec<ChunkMatch>
```
按 `(document_id, chunk_index)` 去重，`score = Σ 1/(k + rank)`（rank 从 1），降序截 limit。单测：去重累加、rank 权重、单列表空。

### 4. 新建 `src/rerank.rs`
```rust
#[async_trait]
pub(crate) trait Reranker: Send + Sync {
    async fn rerank(&self, query: &str, candidates: Vec<ChunkMatch>, top_k: usize)
        -> Result<Vec<ChunkMatch>, BackendError>;
}
pub(crate) struct NoopReranker;        // 截断 top_k，零延迟
pub(crate) struct LlmReranker { client, endpoint: "{base}/chat/completions", api_key, model, top_n: usize }
```
`LlmReranker` 镜像 `OllamaEmbedder`（embedding.rs:90-148）的 reqwest 模式，30s 超时，不发探针。listwise prompt：编号候选列表（text 截 ~500 字符），System 要求只输出 JSON 整数数组（降序），`temperature:0`。解析 `choices[0].message.content` 首个 `[...]`，校验 index 范围/无重复；**校验失败回退原顺序截 top_k（不返回 Err）**，仅网络层失败返回 Err。`error.rs` 新增 `BackendError::Rerank(String)` 变体 + 构造器，`From` 映射到 503。单测：合法 JSON 排序、非法 JSON 回退、越界 index 回退、noop 截断。

### 5. `src/config.rs` 扩展
`Config` 增字段：`search_mode: SearchMode`（Hybrid 默认）、`rrf_k: u32`（60）、`rerank_api_base: Option<String>`（默认回退 `embedding_api_base`）、`rerank_model: Option<String>`、`rerank_top_n: usize`（20）。env：`SEARCH_MODE`/`RRF_K`/`RERANK_API_BASE`/`RERANK_MODEL`/`RERANK_TOP_N`。helper `use_rerank()` = `rerank_model.is_some() && rerank_api_base.is_some()`。`SearchMode` 定义在 `model.rs`，config 引用。

### 6. `src/model.rs` 扩展
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SearchMode { Vector, Hybrid }
```
`SearchQuery` 增 `mode: Option<SearchMode>`、`rerank: Option<bool>`（serde 自动从 query string 解析）。`SearchResponse` 不变（hybrid 时 score 为归一化 RRF 分，vector 时为 cosine）。

### 7. `src/vector_store.rs` 扩展
`VectorStore` trait 增方法（trait object 只能调 trait 方法，故必须入 trait）：
```rust
async fn list_chunks(&self) -> Result<Vec<ChunkRecord>, BackendError>;
```
- `InMemoryVectorStore::list_chunks`：读锁返回当前 chunks（fresh start 空）。
- `LanceDbVectorStore::list_chunks`：`table.query().execute()` 全表扫描，抽 `extract_records(&batches) -> Vec<ChunkRecord>` helper（与 `extract_matches` 并列，解 `FixedSizeListArray` 向量列）。

### 8. `src/store.rs` 改造（核心）
- `AppState` 增字段：`keyword_index: Arc<dyn KeywordIndex>`、`reranker: Option<Arc<dyn Reranker>>`、`config: Config`。
- `AppState::new`：构造 `keyword_index` → `vector_store.list_chunks().await` rehydrate BM25（InMemory 空、LanceDB 重建）→ 按 `use_rerank()` 构造 `LlmReranker`（复用 `embedding_api_key`）→ spawn `import_worker` 传入 `keyword_index`。
- `import_worker`/`process_import` 签名增 `keyword_index` 参数。写入阶段用 `tokio::try_join!` 并发 vector+keyword 的 `remove_document` 与 `upsert`（`records.clone()` 一份给 BM25）。
- `search()` 重写：解析 `mode`/`want_rerank`；over-fetch `pool = want_rerank ? max(rerank_top_n, limit) : limit`；embed；
  - **Vector**：`vector_store.search(pool)` → 可选 rerank。
  - **Hybrid**：`tokio::join!` 并发两路 search → `rrf_fuse(pool, k)` → **重缩放** `score /= (num_lists/(k+1))` 归一到 [0,1] → 可选 rerank。
  - 兜底截 limit → `enrich_search`。

### 9. `src/lib.rs`
注册 `mod chunk; mod fusion; mod keyword_index; mod rerank;`。

### 10. Makefile
`rag-smoke`（grep `'"text"'`）无需改，仍通过。新增可选 `rag-hybrid-smoke` 目标：起 LanceDB + Ollama embedding，上传 fixtures，验证 hybrid 检索返回 text 且相关文档排前。

## 复用现有
- `OllamaEmbedder` 的 reqwest 客户端模式 → `LlmReranker`。
- `InMemoryVectorStore::upsert` 的 remove-then-insert 语义 → `InMemoryBm25Index::upsert`。
- `chunk_text`（rag.rs）导入流程不变。
- `enrich_search`（store.rs:312）补文档名不变。

## 验证
1. `cargo fmt && cargo clippy --all-targets -- -D warnings && cargo test --all-targets` 全绿。
2. `make rag-smoke` 仍通过。
3. 重启后端（LanceDB + arctic-embed2 + `RERANK_MODEL=llama3.1:8b`），`make rag-fixtures` 灌入 3 文档。
4. API 对比（curl `/api/search`）：
   - `q=红烧肉&mode=vector` vs `mode=hybrid`：hybrid 应更准。
   - `q=红烧肉&mode=hybrid&rerank=true`：LLM 重排后红烧肉文档稳居 #1，score 为归一化分。
   - `q=Tokio&mode=hybrid`：验证精确词 BM25 通道命中 Rust 文档（专名召回）。
5. 前端 `App.jsx:414` 百分比显示正常（hybrid top ~100%，非 3%）。
6. 重启后端验证 BM25 rehydrate：重启后立即搜「红烧肉」，hybrid 仍命中（无需重新上传）。

## 风险
- BM25 内存索引重启 rehydrate：LanceDB 全表扫描，个人规模（数百 chunk）毫秒级，可接受。
- LLM rerank 延迟 2-4s/次，默认关闭；解析失败回退原顺序，不影响可用性。
- RRF k=60 为经验默认，可经 `RRF_K` 调；hybrid score 经归一化后语义与前端一致。
- jieba 词典加载 ~10-30ms，`OnceLock` 全进程一次。

## 已验证（2026-08-07）

**质量门**：`cargo fmt --check` / `cargo clippy --all-targets -- -D warnings` / `cargo test --all-targets`（22 测试）/ `cargo doc --no-deps` 全绿；`make rag-hybrid-smoke`（hash embedding + LanceDB，5 种模式）通过。

**端到端**（Ollama `snowflake-arctic-embed2` + `llama3.1:8b` rerank，3 文档 fixtures）：

| 查询 | vector top1 (score) | hybrid top1 (score) | hybrid+rerank top1 |
|------|---------------------|---------------------|--------------------|
| 并发安全 | doc-rust (0.2956) | doc-rust (1.0000) | doc-rust (1.0000) |
| 红烧肉 | — | doc-cook (1.0000) | — |
| 如何训练模型 | doc-ml (0.4817) | doc-ml (1.0000) | doc-ml (1.0000) |

- hybrid 模式下精确词命中时 top1 得分 1.0000（向量+关键词双路 rank=1），与次优结果（~0.49）拉开清晰差距；vector 单路 score 信号弱（0.29-0.48）。
- rerank 开关延迟对比：`rerank=false` 0.65s vs `rerank=true` 2.36s（LLM 调用 ~1.7s 开销），证实重排器被调用；3 文档小语料下顺序未变（融合已正确）。
- **BM25 rehydrate**：重启后端（不重传文档）立即搜「并发安全」「红烧肉」，hybrid 仍返回 score=1.0000，证实 `list_chunks` → BM25 重建链路正常。
- 已知限制：`TaskStore` 文档元数据为内存态，重启后 `/api/documents` 列表与 `enrich_search` 的 `document_name` 丢失（向量库与 BM25 数据仍在，检索文本/分数正确）。

