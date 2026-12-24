# 发布与 GitHub Pages 指南

本页说明 `RxNetGen` 的本地双语文档构建、GitHub Pages 自动部署、三工作流 CI/CD 触发矩阵以及版本发布核查清单。

## 本地预览与严格构建

安装文档扩展（`rxnetgen[docs]`）并在本地执行严格构建或实时预览：

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

如需在不改动本地 `.venv` 的前提下执行严格构建验证：

```bash
NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
```

产物输出目录：

- 英文默认站点：`site/index.html`
- 简体中文站点：`site/zh/index.html`

!!! tip "中英文双语对称规范"
    在 `docs/en/` 下新增或重命名页面时，请同步在 `docs/zh/` 下维护对应简体中文页面，并在 `mkdocs.yml` 的 `plugins.i18n.languages[zh].nav_translations` 中补充导航译名。

## 首次启用 GitHub Pages

1. 打开 GitHub 仓库 `LiuGaoyong/RxNetGen`，进入 **Settings → Pages**。
2. 在 **Build and deployment → Source** 下拉菜单选择 **GitHub Actions**。
3. 进入 **Actions → Docs** 手动点击 **Run workflow** 完成首次上线，此后推送 `docs/**` 改动到 `main` 或推送任意 `v*` 版本标签均会自动刷新站点。

上线地址：<https://liugaoyong.github.io/RxNetGen/>。

## 自动化 CI/CD 三工作流触发矩阵

- **代码质量与测试门禁（`ci.yml`）**：
  - 在推送 `main` 与 Pull Request 时运行（通过 `paths-ignore` 自动跳过 `docs/**`、`mkdocs.yml`、`.github/workflows/docs.yml` 与 `**/*.md` 改动），同时支持手动 `workflow_dispatch` 以及由 `publish.yml` 经 `workflow_call` 复用为发版前置门禁。
  - 并行运行 4 个作业：`lint`（`ruff check`、`ruff format --check`、`uv lock --check`）、`typecheck`（Pyright）、`test`（Ubuntu/macOS × Python 3.12/3.13，含 `ray`/`mpi4py` 延迟导入断言与逐进程隔离的 Ray daemon 测试）与 `minimal`（仅安装硬依赖，断言 `ray` 与 `mpi4py` 缺失时核心导入与非 Ray 单元测试全部通过）。
- **双语文档校验与发布（`docs.yml`）**：
  - PR 触及 `docs/**`、`mkdocs.yml`、`src/rxnetgen/**/*.py`、`pyproject.toml` 或 `.github/workflows/docs.yml` 时执行 `mkdocs build --strict` 与渲染 HTML 图标/公式/指令校验（仅构建不部署）；
  - 推送 `main`（同路径）、推送任意 `v*` 标签、发布 GitHub Release 或手动 `workflow_dispatch` 时自动部署至 GitHub Pages。
- **打包与发版（`publish.yml`）**：
  - 仅由 `v*` 标签推送（以及手动 `workflow_dispatch` 干跑打包校验）触发，不再在普通 PR/推送上重复触发 `ci.yml`；
  - 发版前自动串联 `ci.yml` 全量门禁与 `check_tag`（校验标签 `vX.Y.Z` 与 `pyproject.toml` 版本号严格一致），通过后构建 wheel/sdist 与 conda 包、经由 Trusted Publishing 发布 PyPI 并通过原生 `gh release` 创建/更新 GitHub Release。

## 发版核查清单

1. 在 `pyproject.toml` 中更新 `[project].version`。
2. 固定官方 PyPI 源同步刷新双锁文件：
   ```bash
   UV_NO_CONFIG=1 uv lock --default-index https://pypi.org/simple
   pixi lock
   UV_NO_CONFIG=1 uv lock --check --default-index https://pypi.org/simple
   pixi lock --check
   ```
3. 对照 `https://pypi.org/pypi/rxnetgen/json` 核验并更新 `CHANGELOG.md` 的版本标题、日期与 PyPI 链接。
4. 运行本地完整验证：
   ```bash
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples
   uv run pyright
   uv run pytest -k "not ray_daemon"
   NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
   ```
5. 推送 `vX.Y.Z` 标签：`publish.yml` 自动完成测试门禁、PyPI 与 GitHub Release 发布，`docs.yml` 同步刷新 <https://liugaoyong.github.io/RxNetGen/>。
