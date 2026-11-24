# TaskStore SQLite 持久化改造方案

## Context

当前 `TaskStore` 是纯内存结构（`BTreeMap` + `VecDeque` + 内存自增 ID），文档元数据、任务、事件全部在内存，进程重启即丢失。之前测试已暴露问题：重启后 `document_name` 变空、文档列表清空。这是上企业知识库最紧迫的硬伤。

本次改造把 `TaskStore` 从 `Arc<RwLock<TaskStore>>`（内存）迁移到 **纯 SQLite 持久化**，驱动选 **rusqlite（bundled）+ tokio-rusqlite（async 封装）**。单一数据源、重启即恢复、为后续多用户/权限打底。LanceDB 向量数据不动，元数据丢失可接受（重传恢复）。

## 技术选型（已确认）

- **驱动**：`tokio-rusqlite 0.7` + `rusqlite 0.37`（features=["bundled"]，静态编译 SQLite）
- **策略**：纯 SQLite，去内存 BTreeMap，去 `RwLock`；`TaskStore` 持有单 `Connection`（内部 Arc 可 Clone），所有 SQL 经 `conn.call` 串行化
- **所有 TaskStore 方法变 `async`**，调用点加 `.await`

## 表结构（DDL）

启动时 `execute_batch`，WAL 模式提升并发读。

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL, status TEXT NOT NULL, kind TEXT NOT NULL,
    priority TEXT NOT NULL, progress INTEGER NOT NULL, detail TEXT,
    version INTEGER NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL, status TEXT NOT NULL,
    source_chars INTEGER NOT NULL, chunk_count INTEGER NOT NULL, error TEXT,
    created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
);

-- 原始文本单独存，列表查询不读大文本
CREATE TABLE IF NOT EXISTS document_contents (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL, task_id INTEGER NOT NULL,
    task_version INTEGER NOT NULL, occurred_at INTEGER NOT NULL
);

-- 环形缓冲：保留最新 200 条，DB 层原子维护
CREATE TRIGGER IF NOT EXISTS events_trim
AFTER INSERT ON events
WHEN (SELECT COUNT(*) FROM events) > 200
BEGIN
    DELETE FROM events WHERE id = (SELECT id FROM events ORDER BY id ASC LIMIT 1);
END;
```

关键点：`AUTOINCREMENT` 保证 ID 单调不复用；`events_trim` 触发器在事务内执行，COMMIT 一起提交，回滚也一起回滚。

## TaskStore 重构（src/store.rs）

### 结构与构造

```rust
#[derive(Clone)]
pub(crate) struct TaskStore {
    conn: tokio_rusqlite::Connection,  // 内部 Arc，Clone 廉价
}

impl TaskStore {
    pub(crate) async fn open(path: &str) -> Result<Self, ApiError> { /* 建父目录 + open + 建表 */ }
    #[cfg(test)]
    pub(crate) async fn open_in_memory() -> Result<Self, ApiError> { /* 内存 DB + 建表 */ }
}
```

### 闭包错误处理（关键约束）

`conn.call` 闭包签名要求 `FnOnce(&mut Connection) -> Result<R, rusqlite::Error>`。业务错误（NotFound/Conflict）用**嵌套 Result** 表达：

```rust
// 闭包返回 Result<Result<Task, ApiError>, rusqlite::Error>
// 外层 .await.map_err(map_sqlite_err)? 处理传输/SQLite 错误
// 内层 ? 处理业务错误
self.conn.call(move |conn| {
    conn.execute_batch("BEGIN")?;
    let task = fetch_task(conn, id)
        .map_err(|_| ApiError::not_found(format!("task {id} does not exist")))?;
    if task.version != expected_version {
        return Ok(Err(ApiError::conflict(format!("task {id} version mismatch"))));
    }
    // ... UPDATE + record_event ...
    conn.execute_batch("COMMIT")?;
    Ok(Ok(task))
}).await.map_err(map_sqlite_err)??   // 两个 ?：外层 tokio_rusqlite::Error，内层 ApiError
```

无业务错误路径的方法（如 `create`）闭包直接返回 `Result<R, rusqlite::Error>`，单 `?`。

### 内部辅助函数（同步自由函数，接收 `&mut rusqlite::Connection`）

从原 `&mut self` 方法降级为接收连接的函数，在闭包内复用：
- `fetch_task(conn, id) -> rusqlite::Result<Task>`
- `fetch_document(conn, id) -> rusqlite::Result<RagDocument>`
- `create_task_inner(conn, title, priority, kind, detail) -> Result<Task, rusqlite::Error>` — INSERT + record_event
- `set_import_task(conn, task_id, status, progress, detail, event) -> Result<(), rusqlite::Error>` — UPDATE + record_event
- `record_event(conn, kind, task) -> Result<(), rusqlite::Error>` — INSERT events（触发器自动裁剪）
- `progress_for` / `now_unix_seconds` / `page_size` / `validate_*` 不变

### 方法清单（全变 async）

| 方法 | 闭包内逻辑 |
|------|-----------|
| `create` | BEGIN → INSERT tasks → fetch_task → record_event → COMMIT |
| `queue_document` | BEGIN → INSERT documents → INSERT document_contents → create_task_inner → COMMIT |
| `begin_import` | BEGIN → UPDATE documents status=processing → SELECT content → set_import_task → COMMIT |
| `complete_import` | BEGIN → UPDATE documents status=ready,chunk_count → set_import_task → COMMIT |
| `fail_import` | BEGIN → UPDATE documents status=failed,error → set_import_task → COMMIT |
| `update_import_progress` | UPDATE tasks + record_event |
| `get/list/update/delete` | 读/改 tasks，update 含版本校验+事件 |
| `events` | SELECT WHERE id > after LIMIT，latest_event_id = MAX(id) |
| `stats` | 单 SQL 聚合 COUNT + CASE WHEN |
| `documents` | SELECT * FROM documents |
| `enrich_search` | 按 document_id 批量查 name（`json_each` 传 id 数组） |

## AppState 改造（src/store.rs）

```rust
#[derive(Clone)]
pub struct AppState {
    pub(crate) store: Arc<TaskStore>,   // 原 Arc<RwLock<TaskStore>>
    // 其余字段不变
}
```

- `new()`：`TaskStore::open(&config.db_path).await` 初始化
- `search()`：`self.store.enrich_search(matches).await?`
- `import_worker` / `process_import`：参数 `store: Arc<TaskStore>`，调用 `store.begin_import(job).await` / `store.complete_import(...).await`（去 `.write().await`）

## api.rs 改造

10 处 handler 把 `state.store.read/write().await.xxx()` → `state.store.xxx().await?`。原本不返回 `ApiError` 的 `health`/`list_tasks`/`list_events`/`stats`/`list_documents` 改为返回 `Result<Json<T>, ApiError>`（DB 调用可能失败）。

## model.rs 改造

- 4 个枚举加 `as_str()` / `parse()`，字符串值与 serde `rename_all` 一致（`todo`/`in_progress`/`done`、`manual`/`document_import`、`low`/`normal`/`high`、`queued`/`processing`/`ready`/`failed`）
- `TaskEvent.kind`: `&'static str` → `String`（避免从 DB 读 String 时泄漏内存；JSON 输出不变）
- `record_event` 签名相应调整为接收 `&str`

## config.rs 改动

加 `db_path` 字段，env `DATABASE_PATH`，默认 `"data/app.db"`（与 `lancedb_path` 同模式）。`Default` 同步更新。

## Cargo.toml 依赖

```toml
tokio-rusqlite = "0.7"
rusqlite = { version = "0.37", features = ["bundled"] }
```

`bundled` 静态编译 SQLite，避免系统库差异；版本必须对齐（tokio-rusqlite 0.7 依赖 rusqlite 0.37）。

## 测试适配（src/store.rs tests 模块）

- 两个现有测试改用 `TaskStore::open_in_memory().await`，加 `#[tokio::test]`，所有调用加 `.await`
- 新增 `events_ring_buffer_keeps_latest_200`：创建 250 个任务，验证 `SELECT COUNT(*) FROM events` = 200

## 向后兼容

| 数据 | 处理 |
|------|------|
| tasks/events/documents 元数据 | 无历史数据，空 DB 起步 |
| LanceDB 向量数据 | 完全保留不动 |
| document_id 跨存储 | 重启后 SQLite ID 从 1 起；旧 lancedb chunk 的 doc_id 可能不对应，`enrich_search` 已有 `unwrap_or_default()` 兜底，搜索结果 document_name 暂空，重传恢复 |

## 改动文件清单

| 文件 | 改动 |
|------|------|
| `src/store.rs` | **大改**：TaskStore 持 Connection + derive Clone；SCHEMA_SQL 常量；open/open_in_memory；所有方法 async + conn.call 闭包；辅助函数降级为自由函数；AppState.store 类型改 Arc<TaskStore>；import_worker 签名改；测试改 open_in_memory |
| `src/model.rs` | 4 枚举加 as_str/parse；TaskEvent.kind 改 String |
| `src/api.rs` | 10 处去 read/write().await，handler 返回 Result |
| `src/config.rs` | 加 db_path 字段 + env + Default |
| `Cargo.toml` | 加 tokio-rusqlite + rusqlite(bundled) |

## 风险点

1. **闭包 `Send + 'static`**：外部值必须 move 进闭包；`&str`/`u64`/`Option<String>` 注意生命周期
2. **`last_insert_rowid()`**：必须在同一 `conn.call` 闭包内调用
3. **嵌套 Result**：业务错误用 `Ok(Err(ApiError))` 表达，调用处双 `??`
4. **WAL 文件**：正常退出 checkpoint 合并；异常退出下次自动恢复；备份需含 `.db-wal`/`.db-shm`
5. **`usize`↔`i64` 转换**：统一 `as usize`/`as i64`

## 验证步骤

1. `cargo fmt && cargo clippy --all-targets -- -D warnings` 全绿
2. `cargo test --all-targets`：两个改造测试 + 新增触发器测试通过
3. **持久化验证**：启动 → POST /api/tasks 建任务 → 停止 → 重启 → GET /api/tasks 能看到任务、GET /api/events 能看到事件
4. **触发器验证**：批量建 250 任务后 events 恰好 200 条
5. **RAG 全链路**：`make rag-smoke` 或手动上传文档 → 检索 → 重启后 BM25 rehydrate + 元数据仍在
6. **WAL 验证**：`ls data/` 见 app.db / app.db-wal / app.db-shm
