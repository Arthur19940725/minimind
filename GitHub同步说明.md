# GitHub 上传与日常同步说明

本文档记录当前本地代码与个人 GitHub 仓库的对应关系、忽略规则及常用同步命令。

## 1. 远端仓库结构

| 远端名称 | 地址 | 说明 |
|---|---|---|
| `fork` | `https://github.com/Arthur19940725/minimind.git` | 个人 GitHub 仓库（默认分支 `master`） |
| `origin` | `https://github.com/jingyaogong/minimind.git` | 上游官方仓库（源码基线 `96de892`） |

查看当前远端配置：

```powershell
git remote -v
```

## 2. 已收录内容与忽略规则

### 已纳入版本控制
- 上游 MiniMind 全部源码（`model/`、`trainer/`、`dataset/lm_dataset.py`、`scripts/`、`eval_llm.py` 等）
- 根目录文档：[项目教程.md](项目教程.md)、[实战记录与总结.md](实战记录与总结.md)、`GitHub同步说明.md`
- 学习与实验目录：[learning/README.md](learning/README.md)、`00`–`09` 章教程、[验证记录.md](learning/验证记录.md)、`lab.py`、`download_data.py`、`make_identity_data.py`、`api_client.py` 及 `learning/data/` 微型测试样本

### 已通过 `.gitignore` 排除（不会上传）
- 根目录 [.gitignore](.gitignore)：`out`、`dataset/*.jsonl`、`checkpoints/`、`__pycache__/`
- 学习目录 [learning/.gitignore](learning/.gitignore)：`.venv/`、`.venv312/`、`.venv-gpu/`、`artifacts/`、`__pycache__/`

每次提交前建议先用 `git status` 确认没有误加入 `.pth` 权重或大体积 `.jsonl` 数据文件。

## 3. 日常提交流程（推送到个人 GitHub）

修改笔记或勾选 [00-学习目标.md](learning/00-学习目标.md) 后，在仓库根目录执行：

```powershell
# 1. 检查改动文件与排除状态
git status

# 2. 暂存需要提交的文件（例如更新打卡表或笔记）
git add learning/ 项目教程.md 实战记录与总结.md

# 3. 查看即将提交的差异并提交
git diff --cached --stat
git commit -m "docs: update learning progress and notes"

# 4. 推送到个人 GitHub 的 master 分支
git push fork HEAD:master
```

## 4. 多工作树与主目录同步提示

本机存在主目录 `D:\code\minimind` 与 Orca 工作树（如 `pomfret`、`hermit`）。由于 `D:\code\minimind` 和 `pomfret` 中仍有本地未跟踪的同名教程文件，切换或拉取更新前请先检查，避免未跟踪文件冲突：

```powershell
# 拉取个人远端最新引用
git fetch fork

# 查看本地与 fork/master 的差异
git status --short --branch
git diff fork/master --stat
```

若在 `pomfret` 中继续保留 `.venv-gpu/`、`out/`、`checkpoints/` 等本地训练产物，可直接在 `pomfret` 中执行 `git fetch fork` 后将分支重置到 `fork/master`（被 `.gitignore` 忽略的虚拟环境与权重不会被删除，但建议先用 `git diff` 确认无未提交的新改动）。

## 5. 同步上游官方更新（可选）

若后续需要合入上游 `jingyaogong/minimind` 的新提交：

```powershell
git fetch origin
git merge origin/master
git push fork HEAD:master
```

## 6. 转为私有独立仓库（可选）

当前 `Arthur19940725/minimind` 为公开 Fork，GitHub 不支持直接将公开 Fork 改为 Private。若后续需要私有仓库，可新建独立私有库并推送：

```powershell
gh repo create Arthur19940725/minimind-learn --private
git remote add private https://github.com/Arthur19940725/minimind-learn.git
git push -u private HEAD:master
```
